"""Stage independently fenced active-slot copies from the selected two-wave arm."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copy2
import subprocess

from audit_c256_npu_seq_readback import PROFILES
from prepare_c256_slot_seq_readback import MOUNT, OPTION, SCHEDULER, SUPPORT, check, render_future_map, render_scheduler
from prepare_c256_npu_seq_readback import check_device_guard
from stage_c256_prefill_two_waves import stage
from stage_c256_two_wave_tokenizer import TWO_WAVE_WRAPPER, normalized_args
from stage_fuseep_batch_validation_formal import digest, read_manifest


def prepare(reference, selected, candidate, src, input_tokens=262144):
    selected_digest, quality = PROFILES[input_tokens]
    accepted, = (selected / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(accepted) == selected_digest
    assert (selected / "formal.exit").read_text().strip() == "0"
    assert digest(selected / f"fixed-answer-{input_tokens}.json") == quality
    if input_tokens == 65536:
        from stage_c64_prefill_two_waves import stage as stage_64

        staged = stage_64(reference, candidate, "control")
    else:
        staged = stage(reference, candidate, "two-wave")
        assert staged["wrapper_sha256"] == TWO_WAVE_WRAPPER
    assert normalized_args(candidate) == normalized_args(selected)
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    serving = shlex.split(args[-1])
    assert serving[serving.index("--speculative-algorithm") + 1] == "DSPARK"
    assert "--enable-mixed-chunk" not in serving
    assert not any(MOUNT in item or OPTION in item for item in args)
    suffix = f":{SCHEDULER}:ro"
    idx, = (i for i, value in enumerate(args) if value.endswith(suffix))
    old_scheduler = Path(args[idx][:-len(suffix)]).resolve(strict=True)
    old_scheduler.relative_to(candidate)
    scheduler = candidate / "overlay/task18_slot_length_scheduler.py"
    scheduler.write_text(render_scheduler(old_scheduler.read_bytes()))
    args[idx] = str(scheduler) + suffix
    future_map = candidate / "overlay/task18_slot_length_overlap_utils.py"
    future_map.write_text(render_future_map(src.read_bytes()))
    helper = candidate / "overlay" / SUPPORT
    copy2(Path(__file__).with_name(SUPPORT), helper)
    fixtures = {**check(), **check_device_guard(future_map.read_text())}
    entry = args.index("--entrypoint")
    args[entry:entry] = ["-e", f"{OPTION}=1", "-v", f"{future_map}:{MOUNT}:ro",
                        "-v", f"{helper}:/sgl-workspace/sglang/python/{SUPPORT}:ro"]
    name_file = candidate / "name"
    old = name_file.read_text().strip()
    name = f"task18-cold{input_tokens // 1024}-slot-length-copy-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    args[args.index(f"task18.run={old}")] = f"task18.run={name}"
    name_file.write_text(name + "\n")
    launch.write_text(shlex.join(args) + "\n")
    compared = normalized_args(candidate)
    del compared[entry:entry + 6]
    compared[idx] = normalized_args(selected)[idx]
    assert compared == normalized_args(selected)
    review = candidate / "launch-review.json"
    proof = json.loads(review.read_bytes())
    proof["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(proof, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    values = read_manifest(manifest)
    for path in (name_file, launch, review, future_map, scheduler, helper):
        values[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(values.items())))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**staged, "selected_accepted_sha256": selected_digest, "input_tokens": input_tokens,
            "launch_sha256": digest(launch), "scheduler_sha256": digest(scheduler),
            "future_map_sha256": digest(future_map), "helper_sha256": digest(helper), **fixtures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "selected", "candidate", "src"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--input-tokens", type=int, choices=tuple(PROFILES), default=262144)
    args = parser.parse_args()
    print(json.dumps(prepare(args.reference.resolve(strict=True), args.selected.resolve(strict=True),
                             args.candidate.resolve(strict=True), args.src.resolve(strict=True),
                             args.input_tokens), indent=2))
