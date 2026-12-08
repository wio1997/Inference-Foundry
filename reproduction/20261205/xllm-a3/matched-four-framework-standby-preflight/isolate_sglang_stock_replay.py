"""Render a fresh SGLang stock runtime while preserving the measured server flags."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil


OUTPUTS = "/stock-run"
WRITABLE_DIRS = {
    "TMPDIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR",
    "PYTHONPYCACHEPREFIX", "HF_HOME", "ASCEND_PROCESS_LOG_PATH", "ASCEND_WORK_PATH",
    "SGLANG_G48_VALIDATE_DIR", "SGLANG_G95_ROUTE_CAPTURE_DIR", "SGLANG_QLI_LOCAL_WARM_VALIDATION",
}
WRITABLE_FILES = {"SGLANG_BALANCED_REFILL_AUDIT", "SGLANG_COMPLETION_SNAPSHOT_AUDIT"}
AUDIT_DIRS = {
    *(Path("sglang_penalty133") / name for name in (
        "integration", "projection_hits", "smallHC_hits", "empty_sparse_hits", "vendor_hits", "mapping_audit"
    )),
    Path("continuation_G133_fixed_sampling_256K_20261116/capture1/route_histograms"),
    Path("combined_qli_validation"),
}


def prepare(previous, stage):
    old_runtime = previous / "stock/runtime"
    raw = (old_runtime / "standby-launch-argv.json").read_bytes()
    launch_receipt = json.loads((previous / "stock/launch-preflight.json").read_bytes())
    if sha256(raw).hexdigest() != launch_receipt["preflight_argv_sha256"]:
        raise ValueError("Retained launch preimage changed")
    argv = json.loads(raw)
    if argv[:2] != ["docker", "run"] or launch_receipt["runtime_image"] not in argv:
        raise ValueError("Expected the retained stock Docker invocation")
    flags = argv[-1]
    if "sglang.launch_server " not in flags or "--enable-decoder-swa-bounded-replay" in flags:
        raise ValueError("Expected the stock SGLang service flags")
    task_mount, = (i for i in range(1, len(argv)) if argv[i - 1] == "-v" and argv[i].split(":")[1] == "/task")
    if Path(argv[task_mount].split(":")[0]).resolve(strict=True) != old_runtime:
        raise ValueError("Expected the retained stock task mount")

    runtime = stage / "stock/runtime"
    output = stage / "runtime-output"
    output.mkdir()

    def exclude(path, names):
        relative = Path(path).relative_to(old_runtime)
        if relative in AUDIT_DIRS:
            return set(names)
        if relative == Path("."):
            return {name for name in names if name.startswith("replay.") or name in {"results", "client-tmp"}}
        if relative == Path("baseline/sglang"):
            return {"server.log"} & set(names)
        return set()

    shutil.copytree(old_runtime, runtime, symlinks=True, ignore=exclude)
    old_host = str(old_runtime) + "/"
    new_host = str(runtime) + "/"
    writable_task_paths = set(AUDIT_DIRS)
    mapping_plan = None
    for i in range(1, len(argv)):
        if argv[i - 1] == "-v" and argv[i].startswith(old_host):
            argv[i] = new_host + argv[i][len(old_host):]
        if argv[i - 1] != "-e":
            continue
        key, sep, value = argv[i].partition("=")
        if not sep:
            continue
        if key in WRITABLE_DIRS:
            value_path = Path(value)
            if value_path.is_relative_to("/task"):
                writable_task_paths.add(value_path.relative_to("/task"))
            else:
                relative = key.lower()
                (output / relative).mkdir()
                argv[i] = f"{key}={OUTPUTS}/{relative}"
        elif key in WRITABLE_FILES:
            argv[i] = f"{key}={OUTPUTS}/{key.lower()}.jsonl"
        elif key == "SGLANG_G95_MAPPING_AUDIT_PLAN":
            mapping_plan = Path(value).relative_to("/task")
            plan = json.loads((old_runtime / mapping_plan).read_bytes())
            if plan["output_dir"] != "/task/sglang_penalty133/mapping_audit":
                raise ValueError("Mapping audit output must match the retained score gate")

    argv[task_mount] = f"{runtime}:/task:ro"
    mounts = ["-v", f"{output}:{OUTPUTS}"]
    if mapping_plan is None:
        raise ValueError("Expected the measured mapping audit plan")
    if not (runtime / mapping_plan).is_file():
        raise ValueError("The new runtime is missing its mapping audit plan")
    for path in sorted(writable_task_paths):
        if path == Path(".") or ".." in path.parts:
            raise ValueError(f"Invalid writable mount: {path}")
        target = runtime / path
        target.mkdir(parents=True, exist_ok=True)
        target.resolve().relative_to(runtime)
        if path in AUDIT_DIRS and any(target.iterdir()):
            raise ValueError(f"An old audit record survived the replay copy: {path}")
        mounts.extend(["-v", f"{target}:/task/{path}"])
    entry = argv.index("--entrypoint")
    argv[entry:entry] = mounts
    if argv[-1] != flags:
        raise ValueError("Serving flags changed during replay rendering")

    for relative, expected in launch_receipt.get("native_assets", {}).items():
        if sha256((runtime / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Native mounted asset changed: {relative}")
    serialized = (json.dumps(argv, indent=2) + "\n").encode()
    (runtime / "standby-launch-argv.json").write_bytes(serialized)
    launch_receipt["previous_preflight_argv_sha256"] = launch_receipt["preflight_argv_sha256"]
    launch_receipt["preflight_argv_sha256"] = sha256(serialized).hexdigest()
    (stage / "stock/launch-preflight.json").write_text(json.dumps(launch_receipt, indent=2) + "\n")
    print(json.dumps({"retained_flags_sha256": sha256(shlex.join(shlex.split(flags)).encode()).hexdigest(),
                      "fresh_mapping_directory": True,
                      "score_gate_paths_preserved": True,
                      "isolated_audit_dirs": sorted(map(str, AUDIT_DIRS))}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("stage", type=Path)
    args = cli.parse_args()
    prepare(args.previous.resolve(strict=True), args.stage.resolve(strict=True))
