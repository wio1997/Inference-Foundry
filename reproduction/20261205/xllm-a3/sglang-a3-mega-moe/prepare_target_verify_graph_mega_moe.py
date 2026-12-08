"""Limit the optional routed MegaMoE overlay to small target verification graphs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


SRT = "/sgl-workspace/sglang/python/sglang/srt"
GRAPH_ONLY = "SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY"
PROVIDER = "SGLANG_DSV41_ROUTED_MEGA_MOE"
BASELINES = {
    "fuseep_dsv41.py": "006ef9979dcd9a8c3c971ee1f339ff68abed5312fe397303a2b960c213af0769",
    "decode_cuda_graph_runner.py": "7a2665a6976511651cb6dae997398b8954ca47f54cdd74b6b402fa2ff5d944f5",
}
TARGETS = {
    "fuseep_dsv41.py": f"{SRT}/hardware_backend/npu/moe/fuseep_dsv41.py",
    "decode_cuda_graph_runner.py": f"{SRT}/model_executor/runner/decode_cuda_graph_runner.py",
}


def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected exactly one source anchor for {before.strip()}")
    return source.replace(before, after, 1)


def patch_provider(text):
    text = replace(
        text,
        "from contextlib import contextmanager, nullcontext\n",
        "from contextlib import contextmanager, nullcontext\nfrom contextvars import ContextVar\n",
    )
    text = replace(
        text,
        "\n\nclass PrefillRouteWorkspace:",
        """

_in_target_verify_graph = ContextVar("in_target_verify_graph", default=False)


@contextmanager
def target_verify_graph_mega_moe():
    token = _in_target_verify_graph.set(True)
    try:
        yield
    finally:
        _in_target_verify_graph.reset(token)


class PrefillRouteWorkspace:""",
    )
    return replace(
        text,
        """    if routed_mega_moe is not None:
        dispatch_rows = routed_mega_moe.batch_dispatch_rows()
        if dispatch_rows:
            return routed_mega_moe(hidden_states, topk_output, dispatch_rows=dispatch_rows)
""",
        f"""    if routed_mega_moe is not None:
        graph_only = os.environ.get("{GRAPH_ONLY}") == "1"
        if not graph_only or _in_target_verify_graph.get():
            dispatch_rows = routed_mega_moe.batch_dispatch_rows()
            # The adapter derives this padded count from all DP groups.
            if dispatch_rows and (not graph_only or dispatch_rows <= 20):
                return routed_mega_moe(hidden_states, topk_output, dispatch_rows=dispatch_rows)
""",
    )


def patch_runner(text):
    text = replace(text, "import logging\n", "import logging\nimport os\n")
    return replace(
        text,
        """                # Debug replay retains this callback beyond the capture scope.
                with forward_context(
                    ForwardContext(attn_backend=attn_backend),
                    forward_batch=forward_batch,
                ):
""",
        f"""                # Debug replay retains this callback beyond the capture scope.
                moe_scope = contextlib.nullcontext()
                if (
                    self.capture_forward_mode == ForwardMode.TARGET_VERIFY
                    and not self.model_runner.is_draft_worker
                    and self.require_mlp_sync
                    and self.captured_req_width == 5
                    and os.environ.get("{GRAPH_ONLY}") == "1"
                    and os.environ.get("{PROVIDER}") == "1"
                ):
                    from sglang.srt.hardware_backend.npu.moe.fuseep_dsv41 import (
                        target_verify_graph_mega_moe,
                    )

                    moe_scope = target_verify_graph_mega_moe()
                with (
                    forward_context(
                        ForwardContext(attn_backend=attn_backend),
                        forward_batch=forward_batch,
                    ),
                    moe_scope,
                ):
""",
    )


def prepare(source, output):
    transforms = {
        "fuseep_dsv41.py": patch_provider,
        "decode_cuda_graph_runner.py": patch_runner,
    }
    payloads = {}
    for name, transform in transforms.items():
        raw = (source / name).read_bytes()
        if sha256(raw).hexdigest() != BASELINES[name]:
            raise ValueError(f"Unexpected input revision for {name}")
        patched = transform(raw.decode())
        compile(patched, name, "exec")
        payloads[name] = patched.encode()

    output.mkdir()
    receipt = {
        "required_environment": {GRAPH_ONLY: "1", PROVIDER: "1"},
        "scope": {
            "runner": "target verify",
            "synchronized_dp_graph": True,
            "tokens_per_request": 5,
            "max_common_dispatch_rows": 20,
        },
        "baseline_sha256": BASELINES,
        "overlays": {},
    }
    for name, payload in payloads.items():
        (output / name).write_bytes(payload)
        receipt["overlays"][name] = {
            "sha256": sha256(payload).hexdigest(),
            "container_path": TARGETS[name],
        }
    (output / "overlay.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
