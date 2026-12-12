"""Bind two-wave FuseEP dispatch to a qualified long-context reference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copy2, copytree, ignore_patterns
import subprocess

from stage_fuseep_batch_validation_formal import RELATIVE_STAGE_FILES, digest, read_manifest


WRAPPER = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
WRAPPER_SHA = "006ef9979dcd9a8c3c971ee1f339ff68abed5312fe397303a2b960c213af0769"
SPARE_ACCEPTED = "642c5dbf575be97542da7ab91c570dcecb5fd6cd778059e19a1eb48da5371f78"
PRIMARY_ACCEPTED = "1396e2c88ed356d927cd3a8e623c80f1f507c08e9573b9d70b0be1e1889352e8"
COLD128_ACCEPTED = "8425d193a0286c071279be132036b18859c77c6a1aeafdc341c08f78c189b14a"
COLD128_WRAPPER_SHA = "c9878561432789c6d0bfc5e21b8720a0a7c3d27715cfe5f1424d42ec5661951e"
QUALITY = "60233db9d2726a53717d5a802aadd25d2596a8a5e45557cfc4cb94838a0eaf96"
COLD128_QUALITY = "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a"
COLD128_GRAPH = "/sgl-workspace/sglang/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
COLD128_EXTERNAL_MOUNTS = {
    WRAPPER: COLD128_WRAPPER_SHA,
    COLD128_GRAPH: "cfc19d2f0e5b14263c4b1c78e3e092372fa61b34166b7de446a3a963cd45b501",
}
PROFILES = {
    SPARE_ACCEPTED: ("087911da4aba253c21a960be570ebadcdb682397efb16d2d6832cd9f304f14de",
                     "e6b9386f0ca8c7fd34ea23db114733d6ed40c98781181e60cc5f63220bb127a1"),
    PRIMARY_ACCEPTED: ("633400f9520fc6fefb725f6e96acaad1eaa057bd7d1b429ee07459a473655b85",
                       "eece2930cec5ea94532babd5e71c9e8f3597c2b2feb0543e8f1ccb26c7cd2781"),
    COLD128_ACCEPTED: ("4f24e95b5083d42a424ed6610199bd8c72d5f42364207d63e7e072736fec5b40",
                       "d9eb86fb4f46760ac9cad2d602d4dd21608183f401715ba78e4d6ea82469a00c"),
}
ASSET_OVERRIDES = {
    "relocate_sglang_bounded_replay.py": (
        "fe47b2da8250fd224fd789395f81dc5fe6934afba3135cd87e5dfac69ed5c732",
        "70edab4268aa829e8580afc27b513bbd173c32ed165394f069a91639d6fa4b38",
    ),
    "runtime/compat/runtime/g31/engram_gate_a3.py": (
        "e95a7bab9b5bebec43c753589252802bc055d3cd81bb2af6ccd765f16ef853a9",
        "546e9dac51436d31d47bdd459bc4cdd0c41dbc8e7c453e27fa3da57dcc684de5",
    ),
    "runtime/compat/runtime/g33/engram_npu_uva.py": (
        "e1d1a3ede48fd3e476c361aa2a8618a26fa6119161a7bf82697623d63d5968cf",
        "6e1dd3b02ad3a340c2b1203e86ef7193c33816517076498d708616470fd94387",
    ),
}


def clone_frozen_assets(reference, candidate, args, output, overrides):
    transfer = read_manifest(reference / "transfer-files.sha256")
    effective = read_manifest(reference / "inputs.sha256")
    assert RELATIVE_STAGE_FILES <= transfer.keys() and RELATIVE_STAGE_FILES <= effective.keys()
    for name, (archived, active) in overrides.items():
        assert transfer[name] == archived and effective.get(name) in (None, active)
        effective[name] = active
    for name in (transfer.keys() & effective.keys()) - RELATIVE_STAGE_FILES - overrides.keys():
        assert transfer[name] == effective[name]
    assets = {**transfer, **effective}
    for name, expected in sorted(assets.items()):
        relative = Path(name)
        assert not relative.is_absolute() and ".." not in relative.parts
        source = reference / relative
        source.resolve(strict=True).relative_to(reference)
        assert source.is_file() and not source.is_symlink() and digest(source) == expected, name
        destination = candidate / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, destination)
    for name in ("transfer-files.sha256", "relocation-inputs.json"):
        copy2(reference / name, candidate / name)
    (candidate / "inputs.sha256").write_text("".join(f"{value}  {key}\n" for key, value in sorted(effective.items())))
    cache, = (Path(x.removeprefix("TRITON_CACHE_DIR=")).relative_to("/task")
              for x in args if x.startswith("TRITON_CACHE_DIR="))
    source_cache = reference / "runtime" / cache
    source_cache.resolve(strict=True).relative_to(reference)
    assert not any(p.is_symlink() for p in source_cache.rglob("*"))
    target_cache = candidate / "runtime" / cache
    copytree(source_cache, target_cache, ignore=ignore_patterns("*.tmp", "*.lock"))
    (candidate / "runtime" / output).parent.mkdir(parents=True, exist_ok=True)
    assert not (candidate / "runtime" / output).exists()
    return len(assets), sum(p.is_file() for p in target_cache.rglob("*"))


HELPER = '''
_two_wave_steps = 0


def _dispatch_two_waves(layer, hidden, ids, probs, active, name, group, local_experts):
    global _two_wave_steps
    rows = hidden.shape[0]
    if rows < 2048:
        # All EP ranks invoke both waves even if local rows include padding.
        # False mask entries contribute no expert routes.
        def padded(value):
            target = value.new_zeros((2048, *value.shape[1:]))
            target[:rows].copy_(value)
            return target

        hidden, ids, probs, active = (padded(value) for value in (hidden, ids, probs, active))
    output = torch.zeros_like(hidden)
    counts = torch.empty((local_experts,), dtype=torch.int32, device=hidden.device)
    for start in (0, 1024):
        stop = start + 1024
        torch.ops.sglang_dsv41_fused.dispatch(
            hidden[start:stop], [layer.w13_weight], [layer.w2_weight], ids[start:stop],
            [layer.w13_weight_scale], [layer.w2_weight_scale], probs[start:stop],
            name, 98304, 10.0, group.size(), active[start:stop], output[start:stop], counts,
        )
    if layer.layer_id == 0:
        _two_wave_steps += 1
        if _two_wave_steps == 1 or _two_wave_steps % 16 == 0:
            import logging
            import time

            logging.getLogger(__name__).info(
                "TASK18_TWO_RECEIVE_WAVES rank=%d sample=%d source_rows=%d epoch_ns=%d",
                group.rank(), _two_wave_steps, rows, time.time_ns(),
            )
    return output[:rows]


'''


def render(raw, wrapper_sha=WRAPPER_SHA):
    assert sha256(raw).hexdigest() == wrapper_sha
    source = raw.decode()
    marker = "def forward_fuseep_dsv41(layer, hidden_states, topk_output):\n"
    anchor = "        if exact:\n            capacity = exact_received_capacity"
    assert source.count(marker) == source.count(anchor) == 1
    source = source.replace(marker, HELPER + marker)
    source = source.replace(anchor, '''        # This guard is based on the shared DP metadata and static target
        # geometry. Rank-local row count cannot choose a different collective.
        if (exact and type(layer.layer_id) is int and layer.layer_id < 20 and capacity >= 98304
                and tuple(global_tokens) == (8192, 8192, 8192, 8192)):
            from sglang.srt.model_executor.runner import get_is_capture_mode
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
                is_in_breakable_cuda_graph,
            )

            if not get_is_capture_mode() and not is_in_breakable_cuda_graph():
                return _dispatch_two_waves(
                    layer, hidden_states, ids, probs, active, _group_names[group_key], group, local_experts,
                )
''' + anchor)
    compile(source, WRAPPER, "exec")
    return source


def stage(reference, candidate, mode):
    accepted, = (reference / "runtime/results/sglang").glob("*/accepted_phases.json")
    accepted_sha = digest(accepted)
    assert accepted_sha in PROFILES and (reference / "formal.exit").read_text().strip() == "0"
    launch_sha, inputs_sha = PROFILES[accepted_sha]
    assert digest(reference / "launch.sh") == launch_sha
    assert digest(reference / "inputs.sha256") == inputs_sha
    cold128 = accepted_sha == COLD128_ACCEPTED
    input_tokens = 131072 if cold128 else 262144
    wrapper_sha = COLD128_WRAPPER_SHA if cold128 else WRAPPER_SHA
    quality = COLD128_QUALITY if cold128 else QUALITY
    assert digest(reference / f"fixed-answer-{input_tokens}.json") == quality
    assert not any(candidate.iterdir())
    args = shlex.split((reference / "launch.sh").read_text())
    runtime = shlex.split(args[-1])
    assert "--enable-mixed-chunk" not in runtime
    assert "SGLANG_DSV41_FUSED_MOE_MAX_RECV_TOKENS=196608" in args
    key = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (reference / "runtime" / Path(x[len(key):]).relative_to("/task") for x in args if x.startswith(key))
    output = Path(json.loads(plan.read_bytes())["output_dir"]).relative_to("/task")
    overrides = {name: p for name, p in ASSET_OVERRIDES.items()
                 if accepted_sha != PRIMARY_ACCEPTED or name != "relocate_sglang_bounded_replay.py"}
    frozen, seeds = clone_frozen_assets(reference, candidate, args, output, overrides)
    (candidate / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    external = COLD128_EXTERNAL_MOUNTS if cold128 else {}
    copied = []
    for i, (op, term) in enumerate(zip(args, args[1:]), 1):
        if op != "-v":
            continue
        host, container, *flags = term.split(":")
        source = Path(host)
        if container in external:
            assert not source.is_relative_to(reference) and flags == ["ro"]
            assert source.is_file() and not source.is_symlink() and digest(source) == external[container]
            target = candidate / "scoped-graph-inputs" / source.name
            target.parent.mkdir(exist_ok=True)
            copy2(source, target)
            copied.append(target)
            args[i] = ":".join((str(target), container, *flags))
        elif source.is_relative_to(reference):
            target = candidate / source.relative_to(reference)
            if source.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            target.resolve(strict=True).relative_to(candidate)
            args[i] = ":".join((str(target), container, *flags))
    suffix = f":{WRAPPER}:ro"
    wrapper, = (Path(x[:-len(suffix)]) for x in args if x.endswith(suffix))
    wrapper.resolve(strict=True).relative_to(candidate)
    assert len(copied) == len(external)
    assert not wrapper.is_symlink() and digest(wrapper) == wrapper_sha
    if mode == "two-wave":
        wrapper.write_text(render(wrapper.read_bytes(), wrapper_sha))
    name = f"task18-cold{input_tokens // 1024}-receive-{mode}-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    label, = (i for i, value in enumerate(args) if value.startswith("task18.run="))
    args[label] = "task18.run=" + name
    name_file = candidate / "name"
    name_file.write_text(name + "\n")
    launch = candidate / "launch.sh"
    launch.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    meta = json.loads(review.read_bytes())
    meta["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(meta, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    values = read_manifest(manifest)
    for path in {name_file, launch, review, wrapper, *copied}:
        values[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(values.items())))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    result = {"source_accepted_sha256": accepted_sha, "mode": mode, "wrapper_sha256": digest(wrapper),
              "launch_sha256": digest(launch), "frozen_inputs": frozen + len(copied), "compile_seeds": seeds}
    if cold128:
        result["input_tokens"] = input_tokens
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("mode", choices=("control", "two-wave"))
    args = parser.parse_args()
    print(json.dumps(stage(args.reference.resolve(strict=True), args.candidate.resolve(strict=True), args.mode), indent=2))
