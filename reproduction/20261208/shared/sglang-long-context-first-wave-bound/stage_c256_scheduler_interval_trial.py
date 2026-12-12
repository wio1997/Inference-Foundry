"""Attach bounded scheduler timing to the selected cold 256K two-wave recipe."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copy2
import subprocess

from stage_c256_prefill_two_waves import QUALITY, stage
from stage_c256_two_wave_tokenizer import TWO_WAVE_ACCEPTED, TWO_WAVE_WRAPPER, normalized_args
from stage_fuseep_batch_validation_formal import digest, read_manifest


SCHEDULER = "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py"
SCHEDULER_SHA = "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990"
METHODS = {"ingest_requests": "ingest", "get_next_batch_to_run": "select", "run_batch": "dispatch",
           "process_batch_result": "recycle", "launch_batch_sample_if_needed": "sample"}
HELPERS = ("profile_c256_first_prefill.py", "profile_c256_scheduler_intervals.py")


def render(raw):
    assert sha256(raw).hexdigest() == SCHEDULER_SHA
    source = raw.decode()
    owner, = (node for node in ast.parse(source).body
              if isinstance(node, ast.ClassDef) and node.name == "Scheduler")
    methods = {node.name: node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name in METHODS}
    assert methods.keys() == METHODS.keys()
    lines = source.splitlines(keepends=True)
    for node in sorted(methods.values(), key=lambda item: item.lineno, reverse=True):
        insertion = min([node.lineno] + [d.lineno for d in node.decorator_list])
        lines.insert(insertion - 1, f'    @task18_trace_stage("{METHODS[node.name]}")\n')
    lines.insert(owner.lineno - 1, "from profile_c256_scheduler_intervals import (\n"
                 "    trace_stage as task18_trace_stage, trace_worker as task18_trace_worker,\n)\n\n\n")
    source = "".join(lines)
    old = """                        # FIXME: pp is not compatible with overlap
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, **fwd_kwargs
                        )
"""
    new = """                        # FIXME: pp is not compatible with overlap
                        batch_result = task18_trace_worker(
                            self, batch, self.model_worker.forward_batch_generation, fwd_kwargs
                        )
"""
    assert source.count(old) == 1
    source = source.replace(old, new)
    compile(source, SCHEDULER, "exec")
    return source


def prepare(reference, selected, arm):
    accepted, = (selected / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert digest(accepted) == TWO_WAVE_ACCEPTED
    assert (selected / "formal.exit").read_text().strip() == "0"
    assert digest(selected / "fixed-answer-262144.json") == QUALITY
    staged = stage(reference, arm, "two-wave")
    assert staged["wrapper_sha256"] == TWO_WAVE_WRAPPER
    assert normalized_args(arm) == normalized_args(selected)
    launch, name_file = arm / "launch.sh", arm / "name"
    args = shlex.split(launch.read_text())
    suffix = f":{SCHEDULER}:ro"
    index, = (i for i, value in enumerate(args) if value.endswith(suffix))
    native = Path(args[index][:-len(suffix)]).resolve(strict=True)
    native.relative_to(arm)
    overlay = arm / "overlay/task18_c256_scheduler_intervals.py"
    overlay.write_text(render(native.read_bytes()))
    args[index] = str(overlay) + suffix
    copied = [overlay]
    entry = args.index("--entrypoint")
    for name in HELPERS:
        helper = arm / "overlay" / name
        assert not helper.exists()
        copy2(Path(__file__).with_name(name), helper)
        copied.append(helper)
        args[entry:entry] = ["-v", f"{helper}:/sgl-workspace/sglang/python/{name}:ro"]
        entry += 2
    original = name_file.read_text().strip()
    name = "task18-cold256-scheduler-intervals-" + arm.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    args[args.index(f"task18.run={original}")] = f"task18.run={name}"
    name_file.write_text(name + "\n")
    launch.write_text(shlex.join(args) + "\n")
    (arm / "runtime/c256-scheduler-intervals").mkdir(mode=0o700)
    review = arm / "launch-review.json"
    proof = json.loads(review.read_bytes())
    proof["formal_launch_sha256"] = digest(launch)
    review.write_text(json.dumps(proof, indent=2) + "\n")
    manifest = arm / "inputs.sha256"
    values = read_manifest(manifest)
    for path in (name_file, launch, review, *copied):
        values[path.relative_to(arm).as_posix()] = digest(path)
    manifest.write_text("".join(f"{value}  {key}\n" for key, value in sorted(values.items())))
    subprocess.run(["bash", "-n", str(launch)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=arm, check=True)
    return {**staged, "selected_two_wave_accepted_sha256": TWO_WAVE_ACCEPTED, "launch_sha256": digest(launch),
            "scheduler_sha256": digest(overlay), "helper_sha256": {file.name: digest(file) for file in copied[1:]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "selected", "arm"):
        parser.add_argument(key, type=Path)
    print(json.dumps(prepare(**{key: value.resolve(strict=True) for key, value in vars(parser.parse_args()).items()}),
                     indent=2))
