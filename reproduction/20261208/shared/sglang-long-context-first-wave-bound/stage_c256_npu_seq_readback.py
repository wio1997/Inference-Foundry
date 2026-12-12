"""Stage one opt-in NPU readback candidate against the selected two-wave arm."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from prepare_c256_npu_seq_readback import MOUNT, OPTION, SOURCE_SHA, check, render
from stage_c256_prefill_two_waves import QUALITY, stage
from stage_c256_two_wave_tokenizer import TWO_WAVE_ACCEPTED, TWO_WAVE_WRAPPER, normalized_args
from stage_fuseep_batch_validation_formal import digest, read_manifest


def prepare(reference, selected, candidate, src):
    accepted, = (selected / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(accepted) == TWO_WAVE_ACCEPTED
    assert (selected / "formal.exit").read_text().strip() == "0"
    assert digest(selected / "fixed-answer-262144.json") == QUALITY
    staged = stage(reference, candidate, "two-wave")
    assert staged["wrapper_sha256"] == TWO_WAVE_WRAPPER
    assert normalized_args(candidate) == normalized_args(selected)
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    serving = shlex.split(args[-1])
    assert serving[serving.index("--speculative-algorithm") + 1] == "DSPARK"
    assert not any(MOUNT in item or OPTION in item for item in args)
    overlay = candidate / "overlay/task18_npu_ready_overlap_utils.py"
    overlay.write_text(render(src.read_bytes()))
    fixtures = check(overlay.read_text())
    index = args.index("--entrypoint")
    args[index:index] = ["-e", f"{OPTION}=1", "-v", f"{overlay}:{MOUNT}:ro"]
    name_file = candidate / "name"
    old = name_file.read_text().strip()
    name = "task18-cold256-ready-seq-copy-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    args[args.index(f"task18.run={old}")] = f"task18.run={name}"
    name_file.write_text(name + "\n")
    launch.write_text(shlex.join(args) + "\n")
    comparison = normalized_args(candidate)
    del comparison[index:index + 4]
    assert comparison == normalized_args(selected)
    review = candidate / "launch-review.json"
    proof = json.loads(review.read_bytes())
    proof["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(proof, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    values = read_manifest(manifest)
    for path in (name_file, launch, review, overlay):
        values[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(values.items())))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**staged, "selected_accepted_sha256": TWO_WAVE_ACCEPTED, "launch_sha256": digest(launch),
            "native_future_map_sha256": SOURCE_SHA, "candidate_future_map_sha256": digest(overlay), **fixtures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "selected", "candidate", "src"):
        parser.add_argument(key, type=Path)
    print(json.dumps(prepare(**{key: value.resolve(strict=True) for key, value in vars(parser.parse_args()).items()}),
                     indent=2))
