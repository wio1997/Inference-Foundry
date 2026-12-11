"""Attach the early-readback candidate to the verified cold 64K control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from prepare_early_decode_readback import render_scheduler, render_worker


SRT = "/sgl-workspace/sglang/python/sglang/srt"
SCHEDULER_MOUNT = f"{SRT}/managers/scheduler.py"
WORKER_MOUNT = f"{SRT}/speculative/dspark_components/dspark_worker_v2.py"


def stage(control, candidate, worker_source, mode):
    from stage_early_prefill import ACCEPTED, INPUTS, LAUNCH
    from stage_fuseep_batch_validation_formal import read_manifest
    from stage_graph_query_readback import stage as clone_control

    if mode not in ("native", "shadow", "early"):
        raise ValueError("Readback mode must be native, shadow or early")
    worker = render_worker(worker_source.read_bytes())
    compile(worker, WORKER_MOUNT, "exec")
    proof = clone_control(control, candidate, ACCEPTED, LAUNCH, INPUTS,
                          build_backend=None, run_label="dspark-readback-" + mode)
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    target = f":{SCHEDULER_MOUNT}:ro"
    scheduler, = (Path(value[:-len(target)]) for option, value in zip(args, args[1:])
                  if option == "-v" and value.endswith(target))
    scheduler.resolve(strict=True).relative_to(candidate.resolve())
    if scheduler.is_symlink():
        raise ValueError("Refusing to overwrite a shared scheduler")
    code = render_scheduler(scheduler.read_bytes())
    compile(code, SCHEDULER_MOUNT, "exec")
    scheduler.write_text(code)
    overlay = candidate / "overlay/task18_early_readback_worker.py"
    overlay.write_text(worker)

    assert not any(arg.endswith(f":{WORKER_MOUNT}:ro") for arg in args)
    assert not any(arg.startswith("SGLANG_TASK18_DECODE_READBACK=") for arg in args)
    overlay_args = ["-v", f"{overlay.resolve()}:{WORKER_MOUNT}:ro", "-e", f"SGLANG_TASK18_DECODE_READBACK={mode}"]
    # Docker options must precede the image and command; the server arguments stay byte-identical.
    entry = args.index("--entrypoint")
    args[entry:entry] = overlay_args
    launch.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = sha256(launch.read_bytes()).hexdigest()
    review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for file in (scheduler, overlay, launch, review):
        entries[file.relative_to(candidate).as_posix()] = sha256(file.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(entries.items())))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "candidate_launch_sha256": details["formal_launch_sha256"],
            "scheduler_sha256": sha256(scheduler.read_bytes()).hexdigest(),
            "worker_sha256": sha256(overlay.read_bytes()).hexdigest(), "mode": mode}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "worker_source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("mode", choices=("native", "shadow", "early"))
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
