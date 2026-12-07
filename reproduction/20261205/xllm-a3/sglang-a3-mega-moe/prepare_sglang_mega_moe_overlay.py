"""Prepare the routed MegaMoE overlays from the pinned SGLang runtime."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


RELATIVE_SOURCE = Path("continuation_G95_replica_model_fix_20261115/candidate")
FUSEEP_HASH = "b1ef33f54ccc5a10b69b31ece52c366a7efc26b658f6cffba129dd93240b9b1d"
STARTUP_HASH = "a5c1364a1ba65874f7c0f13cb7d59a43353b3ae41d21bb08bff8057fad7daeba"
MOE_CONTAINER = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe"
OPTION = "SGLANG_DSV41_ROUTED_MEGA_MOE=1"


def pinned_text(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected baseline source for {path.name}")
    return raw.decode()


def replace_anchor(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one source anchor for {old.strip()}")
    return source.replace(old, new, 1)


def prepare(runtime, output):
    source = runtime / RELATIVE_SOURCE
    fuseep = pinned_text(source / "fuseep_dsv41.py", FUSEEP_HASH)
    startup = pinned_text(source / "a3_fuseep_startup.py", STARTUP_HASH)
    fuseep = replace_anchor(
        fuseep,
        "    _load_binding()\n    group = get_parallel().moe_ep_group.device_group\n",
        """    routed_mega_moe = getattr(layer, "task18_routed_mega_moe", None)
    if routed_mega_moe is not None:
        dispatch_rows = routed_mega_moe.batch_dispatch_rows()
        if dispatch_rows:
            return routed_mega_moe(hidden_states, topk_output, dispatch_rows=dispatch_rows)
    _load_binding()
    group = get_parallel().moe_ep_group.device_group
""",
    )
    startup = replace_anchor(
        startup,
        "            assert out.shape == x.shape and torch.isfinite(out).all().item()\n",
        """            assert out.shape == x.shape and torch.isfinite(out).all().item()
            if os.environ.get('SGLANG_DSV41_ROUTED_MEGA_MOE') == '1':
                from sglang.srt.hardware_backend.npu.moe.sglang_mega_moe_routed import prepare_routed_experts
                target_layers = [module for module in layers if module.num_experts == 400]
                if not target_layers or target_layers[0] is not layer:
                    raise RuntimeError('Expected a target FuseEP layer for the startup comparison')
                prepare_routed_experts(target_layers, x, StandardTopKOutput(weights, ids, None), out)
""",
    )
    helper = Path(__file__).with_name("sglang_mega_moe_routed.py").read_text()
    payloads = {
        "fuseep_dsv41.py": fuseep,
        "a3_fuseep_startup.py": startup,
        "sglang_mega_moe_routed.py": helper,
    }
    targets = {
        "fuseep_dsv41.py": f"{MOE_CONTAINER}/fuseep_dsv41.py",
        "a3_fuseep_startup.py": f"/task/{RELATIVE_SOURCE}/a3_fuseep_startup.py",
        "sglang_mega_moe_routed.py": f"{MOE_CONTAINER}/sglang_mega_moe_routed.py",
    }
    for name, content in payloads.items():
        compile(content, name, "exec")
    output.mkdir()
    for name, content in payloads.items():
        (output / name).write_text(content)
    receipt = {
        "option": OPTION,
        "baseline": {"fuseep_dsv41.py": FUSEEP_HASH, "a3_fuseep_startup.py": STARTUP_HASH},
        "overlays": {
            name: {"sha256": sha256(content.encode()).hexdigest(), "container_path": targets[name]}
            for name, content in payloads.items()
        },
    }
    (output / "overlay.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.runtime.resolve(strict=True), args.output.resolve()), indent=2))
