"""Change the admitted cold-64K Decode batch threshold from zero to one."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from dp_sync_shm import SharedExchange
import prepare_cold64_tail_tokenizer as relocation
from stage_fuseep_batch_validation_formal import digest, read_manifest


PROFILE = 65536
LAUNCH = "b966a92732d57f407cc6f7df27181e2fb0eb7f6e026c30743bad11fefd8487ae"
INPUTS = "a269fbec592f645ea90eb25b63061c68f66d1f8f548568617221bfb48d0d15b9"
ACCEPTED = "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
LIBRARY = "e2dd6c26f4917b51796e2fb26a2f358627875ba084c2e5eadf69bf4efd9e2486"
SCHEDULER = "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990"
FLAG = "--prefill-decode-interval-min-bs"


def stage(control, candidate):
    accepted, = (control / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(accepted) == ACCEPTED
    scheduler = control / "runtime/completion_overlays/scheduler.py"
    assert digest(scheduler) == SCHEDULER
    relocation.CONTROLS[PROFILE] = (LAUNCH, QUALITY)
    relocation.INPUTS_SHA = INPUTS
    binding = relocation.stage(control, candidate, PROFILE)

    shared = candidate / "runtime/dp-sync-shm"
    state = shared / "exchange.bin"
    library = shared / "libdp_sync_shm.so"
    assert digest(library) == LIBRARY
    assert state.relative_to(candidate).as_posix() not in read_manifest(candidate / "inputs.sha256")
    state.unlink(missing_ok=True)
    exchange = SharedExchange(library, state, 16, 13, create=True)
    exchange.close()

    launcher = candidate / "launch.sh"
    args = shlex.split(launcher.read_text())
    original = shlex.split((control / "launch.sh").read_text())
    assert args[-1] == f"{original[-1]} {relocation.FLAG}"
    engine = shlex.split(original[-1])
    assert FLAG not in engine and "--prefill-decode-interval" in engine
    assert engine[engine.index("--prefill-decode-interval") + 1] == "2"
    assert "SGLANG_TASK18_DP_SYNC_SHM=/task/dp-sync-shm" in original
    args[-1] = f"{original[-1]} {FLAG} 1"
    assert shlex.split(args[-1]) == engine + [FLAG, "1"]

    name = "task18-sglang-cold64-prefill-min-one-" + candidate.name.rsplit(".", 1)[-1]
    name_file = candidate / "name"
    name_file.write_text(name + "\n")
    args[args.index("--name") + 1] = name
    label, = (i for i, item in enumerate(args) if item.startswith("task18.run="))
    args[label] = "task18.run=" + name
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (launcher, name_file, review):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {"input_tokens": PROFILE, "control_accepted_sha256": ACCEPTED, "control_launch_sha256": LAUNCH,
            "candidate_launch_sha256": digest(launcher), "scheduler_sha256": SCHEDULER,
            "only_serving_arguments_added": [FLAG, "1"], "frozen_input_files": binding["frozen_input_files"],
            "compile_seed_files": binding["compile_seed_files"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.control.resolve(strict=True), args.candidate.resolve(strict=True)), indent=2))
