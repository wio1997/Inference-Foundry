"""Attach the validated A3 paged KV allocator to an isolated bounded-replay run."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil


PARENT_SHA256 = "246e8def385c3f28cab5c6cf041a74176c557085906d878baa906c413642214a"
CANDIDATE_SHA256 = "4cb7ad2141edf27ffc39282efa7b62f09bc85c6ccda5b8cd21807c953db62142"
RUNNER_SHA256 = "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92"
DESTINATION = "/usr/local/python3.12.15/lib/python3.12/site-packages/sgl_kernel_npu/mem_cache/allocator.py"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
BEFORE_AISBENCH = "python3 -B \"$recipe/check_ready.py\" --engine sglang --container \"$name\" >ready.json\n"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def attach(stage, candidate, measured_parent):
    if measured_parent != PARENT_SHA256 or digest(candidate) != CANDIDATE_SHA256:
        raise ValueError("The image allocator does not match the validated parent and candidate")
    if any((stage / name).exists() for name in ("formal.pid", "formal.exit", "allocator-binding.json")):
        raise ValueError("Use a fresh isolated stage")
    launch, runner = (stage / name for name in ("launch.sh", "run_sglang_a3_tail_formal.sh"))
    review_path = stage / "launch-review.json"
    review = json.loads(review_path.read_bytes())
    if digest(launch) != review["formal_launch_sha256"] or digest(runner) != RUNNER_SHA256:
        raise ValueError("The relocated launch or four-tier runner changed")
    args = shlex.split(launch.read_text())
    if args[:2] != ["docker", "run"] or IMAGE not in args or DESTINATION in " ".join(args):
        raise ValueError("Expected the fixed ARM64 image without an existing allocator mount")
    serving_flags = args[-1]
    if "--enable-decoder-swa-bounded-replay" not in serving_flags:
        raise ValueError("Expected the measured bounded-replay server flags")

    runner_source = runner.read_text()
    if runner_source.count(BEFORE_AISBENCH) != 1:
        raise ValueError("Unable to locate the post-start verification boundary")
    check = (
        f'docker exec "$name" sha256sum {shlex.quote(DESTINATION)} >allocator-mounted.sha256\n'
        f'[[ $(cut -d \' \' -f 1 allocator-mounted.sha256) == {CANDIDATE_SHA256} ]]\n'
    )
    overlay = stage / "fixed-allocator.py"
    shutil.copyfile(candidate, overlay)
    index = args.index("--entrypoint")
    args[index:index] = ["-v", f"{overlay}:{DESTINATION}:ro"]
    launch.write_text(shlex.join(args) + "\n")
    runner.write_text(runner_source.replace(BEFORE_AISBENCH, BEFORE_AISBENCH + check))

    previous_digest = review["formal_launch_sha256"]
    review["formal_launch_sha256"] = digest(launch)
    review_path.write_text(json.dumps(review, indent=2) + "\n")
    record = {
        "allocator_parent_sha256": measured_parent,
        "allocator_overlay_sha256": CANDIDATE_SHA256,
        "serving_flags_sha256": hashlib.sha256(serving_flags.encode()).hexdigest(),
        "base_relocated_launch_sha256": previous_digest,
        "candidate_launch_sha256": digest(launch),
        "candidate_runner_sha256": digest(runner),
        "requires_live_sha_check_before_benchmark": True,
    }
    (stage / "allocator-binding.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("allocator", type=Path)
    parser.add_argument("--parent-sha256", required=True)
    args = parser.parse_args()
    attach(args.stage.resolve(strict=True), args.allocator.resolve(strict=True), args.parent_sha256)
