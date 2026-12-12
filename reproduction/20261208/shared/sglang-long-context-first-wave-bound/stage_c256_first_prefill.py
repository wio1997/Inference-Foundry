"""Attach the pure-prefill profiler to the accepted cold 256K recipe."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from prepare_cold128_dynamic_tokenizer import FLAG, stage
from profile_c256_first_prefill import PAIR_OPTION
from stage_c256_prefill_two_waves import QUALITY, stage as stage_two_wave
from stage_c256_two_wave_tokenizer import TWO_WAVE_ACCEPTED, TWO_WAVE_WRAPPER, normalized_args
from stage_fuseep_batch_validation_formal import digest, read_manifest


SCHEDULER = "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py"
SCHEDULER_SHA = "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990"
PREFILL_HELPER = "profile_c256_first_prefill.py"
ACCEPTED = "1396e2c88ed356d927cd3a8e623c80f1f507c08e9573b9d70b0be1e1889352e8"


def render(raw):
    assert sha256(raw).hexdigest() == SCHEDULER_SHA
    source = raw.decode()
    anchor = """                        # FIXME: pp is not compatible with overlap
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, **fwd_kwargs
                        )
"""
    updated = """                        from profile_c256_first_prefill import forward as observe_first_prefill

                        batch_result = observe_first_prefill(
                            self, batch, self.model_worker.forward_batch_generation, fwd_kwargs
                        )
"""
    assert source.count(anchor) == 1
    source = source.replace(anchor, updated)
    compile(source, SCHEDULER, "exec")
    return source


def prepare(reference, candidate, selected_two_wave=None):
    accepted, = (reference / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(accepted) == ACCEPTED
    original = shlex.split((reference / "launch.sh").read_text())
    if selected_two_wave is None:
        proof = stage(reference, candidate, 262144)
    else:
        accepted_two_wave, = (selected_two_wave / "runtime/results/sglang").glob("*/accepted_phases.json")
        assert digest(accepted_two_wave) == TWO_WAVE_ACCEPTED
        assert (selected_two_wave / "formal.exit").read_text().strip() == "0"
        assert digest(selected_two_wave / "fixed-answer-262144.json") == QUALITY
        staged = stage_two_wave(reference, candidate, "two-wave")
        assert staged["wrapper_sha256"] == TWO_WAVE_WRAPPER
        assert normalized_args(selected_two_wave) == normalized_args(candidate)
        proof = {"reference_launch_sha256": digest(selected_two_wave / "launch.sh"),
                 "frozen_input_files": staged["frozen_inputs"], "compile_seed_files": staged["compile_seeds"]}
    launch = candidate / "launch.sh"
    args = shlex.split(launch.read_text())
    if selected_two_wave is None:
        assert args[-1] == f"{original[-1]} {FLAG}"
        args[-1] = original[-1]
    else:
        assert args[-1] == original[-1]

    suffix = f":{SCHEDULER}:ro"
    index, = (i for i, (option, value) in enumerate(zip(args, args[1:]), 1)
              if option == "-v" and value.endswith(suffix))
    native = Path(args[index][:-len(suffix)])
    observer = candidate / "overlay/task18_c256_first_prefill_scheduler.py"
    observer.write_text(render(native.read_bytes()))
    helper = candidate / "overlay" / PREFILL_HELPER
    copyfile(Path(__file__).with_name(PREFILL_HELPER), helper)
    args[index] = str(observer.resolve()) + suffix
    entry = args.index("--entrypoint")
    args[entry:entry] = ["-v", f"{helper.resolve()}:/sgl-workspace/sglang/python/{PREFILL_HELPER}:ro"]
    if selected_two_wave is not None:
        args[entry:entry] = ["-e", f"{PAIR_OPTION}=1"]
    (candidate / "runtime/c256-first-prefill").mkdir()
    name = f"task18-sglang-cold256-first-prefill-{candidate.name.rsplit('.', 1)[-1]}"
    args[args.index("--name") + 1] = name
    label, = (i for i, value in enumerate(args) if value.startswith("task18.run="))
    args[label] = f"task18.run={name}"
    name_file = candidate / "name"
    name_file.write_text(name + "\n")
    launch.write_text(shlex.join(args) + "\n")
    assert shlex.split(launch.read_text())[-1] == original[-1]
    review = candidate / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (observer, helper, name_file, launch, review):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {"scope": "Bounded Prefill diagnostic. The accepted serving command is preserved.",
            "reference_accepted_sha256": ACCEPTED if selected_two_wave is None else TWO_WAVE_ACCEPTED,
            "reference_launch_sha256": proof["reference_launch_sha256"],
            "launch_sha256": digest(launch), "scheduler_sha256": digest(observer), "helper_sha256": digest(helper),
            "same_prefix_two_stage_capture": selected_two_wave is not None,
            "frozen_input_files": proof["frozen_input_files"], "compile_seed_files": proof["compile_seed_files"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--selected-two-wave", type=Path)
    args = parser.parse_args()
    selected = args.selected_two_wave.resolve(strict=True) if args.selected_two_wave else None
    print(json.dumps(prepare(args.reference.resolve(strict=True), args.candidate.resolve(strict=True), selected), indent=2))
