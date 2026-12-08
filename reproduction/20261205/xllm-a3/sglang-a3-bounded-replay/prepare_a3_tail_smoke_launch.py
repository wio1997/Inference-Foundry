"""Prepare a single, reversible SGLang launch from a measured base launcher."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex


IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
SRT = "/sgl-workspace/sglang/python/sglang/srt"
OUTPUTS = "/tail-run"
OVERLAY = "/tail-code"
WRITABLE_DIRS = {
    "TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR",
    "PYTHONPYCACHEPREFIX", "HF_HOME", "ASCEND_PROCESS_LOG_PATH", "ASCEND_WORK_PATH",
    "SGLANG_G48_VALIDATE_DIR", "SGLANG_G95_ROUTE_CAPTURE_DIR", "SGLANG_QLI_LOCAL_WARM_VALIDATION",
}
WRITABLE_FILES = {"SGLANG_BALANCED_REFILL_AUDIT", "SGLANG_COMPLETION_SNAPSHOT_AUDIT"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def with_bounded_replay(argv, stage, name):
    """Inject the candidate source without changing the accepted serving options."""
    if argv[:2] != ["docker", "run"] or IMAGE not in argv or "sglang.launch_server " not in argv[-1]:
        raise ValueError("The base launch differs from the retained A3 runtime")
    if "SGLANG_NPU_V41_A3_COMPAT=1" not in argv or "--enable-decoder-swa-bounded-replay" in argv[-1]:
        raise ValueError("Expected the standard A3 compatibility backend with replay disabled")
    overlay = stage / "overlay"
    hook_mount = f"{overlay / 'deepseek_v4_hook.py'}:{SRT}/arg_groups/deepseek_v4_hook.py:ro"
    batch_mount = f"{overlay / 'forward_batch_info.py'}:{SRT}/model_executor/forward_batch_info.py:ro"
    entrypoint = argv.index("--entrypoint")
    argv[entrypoint:entrypoint] = ["-v", f"{overlay}:{OVERLAY}:ro", "-v", hook_mount, "-v", batch_mount]
    argv[argv.index("--name") + 1] = name
    label, = [i for i, token in enumerate(argv) if token.startswith("task18.run=")]
    argv[label] = "task18.run=" + name
    pythonpath, = [i for i, value in enumerate(argv) if value.startswith("PYTHONPATH=")]
    argv[pythonpath] = "PYTHONPATH=" + OVERLAY + ":" + argv[pythonpath].partition("=")[2]
    argv[-1] += " --enable-decoder-swa-bounded-replay"


def prepare(base, stage, name):
    argv = shlex.split(base.read_text())
    task_mount, = (i for i in range(1, len(argv))
                   if argv[i - 1] == "-v" and argv[i].split(":")[1] == "/task")
    task_root = Path(argv[task_mount].split(":")[0]).resolve(strict=True)
    argv[task_mount] = f"{task_root}:/task:ro"
    output = stage / "runtime-output"
    output.mkdir(exist_ok=False)
    for i in range(1, len(argv)):
        if argv[i - 1] != "-e":
            continue
        key, _, value = argv[i].partition("=")
        if key in WRITABLE_DIRS:
            relative = key.lower()
            (output / relative).mkdir()
            argv[i] = f"{key}={OUTPUTS}/{relative}"
        if key in WRITABLE_FILES:
            argv[i] = f"{key}={OUTPUTS}/{key.lower()}.jsonl"
        if key == "SGLANG_G95_MAPPING_AUDIT_PLAN":
            plan = json.loads((task_root / Path(value).relative_to("/task")).read_text())
            plan["output_dir"] = f"{OUTPUTS}/mapping-audit"
            (output / "mapping-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
            argv[i] = f"{key}={OUTPUTS}/mapping-plan.json"
    overlay_files = ("a3_backend_candidate.py", "a3_swa_tail_runtime.py", "a3_swa_tail_geometry.py",
                     "deepseek_v4_hook.py", "forward_batch_info.py", "a3_tail_dp_exchange.py")
    overlay = stage / "overlay"
    mount_args = ["-v", f"{output}:{OUTPUTS}"]
    # Earlier prefill audit modules use fixed directories instead of env vars.
    for audit_dir in ("integration", "projection_hits", "smallHC_hits", "empty_sparse_hits", "vendor_hits"):
        target = Path("sglang_penalty133") / audit_dir
        if not (task_root / target).is_dir():
            raise ValueError(f"Missing retained audit mount point: {target}")
        local = output / target
        local.mkdir(parents=True)
        mount_args.extend(["-v", f"{local}:/task/{target}"])
    argv[argv.index("--entrypoint"):argv.index("--entrypoint")] = mount_args
    with_bounded_replay(argv, stage, name)
    launch = stage / "launch.sh"
    launch.write_text(shlex.join(argv) + "\n")
    return {"base_launch_sha256": digest(base), "candidate_launch_sha256": digest(launch),
            "overlay_sha256": {file: digest(overlay / file) for file in overlay_files}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    print(json.dumps(prepare(args.base, args.stage.resolve(), args.name), indent=2))
