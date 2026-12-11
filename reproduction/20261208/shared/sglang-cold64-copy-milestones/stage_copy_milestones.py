"""Stage a cold 64K copy-readiness diagnostic on the pinned SGLang control."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from stage_cold64_extend_handoff import SCHEDULER_SHA


MODEL_SHA = "446a7bde07f90ae27690c023ff83d3d1cfe897b73fb7a2d463dcbb6b9eb38c63"
SETUP = '''        copy_parallel = get_parallel()
        if (
            copy_parallel.pp_rank == 0
            and copy_parallel.attn_tp_rank == 0
            and copy_parallel.attn_cp_rank == 0
        ):
            from runpy import run_path

            copy_root = "/task/copy-milestones"
            copy_probe_class = run_path(copy_root + "/copy_milestones.py")["CopyMilestones"]
            self._task18_copy_probe = copy_probe_class(
                copy_root, copy_parallel.dp_rank, copy_parallel.tp_rank,
                self.tp_worker.model_runner.model.model.layers,
            )

'''
LAUNCH_BATCH = '''                copy_probe = getattr(self, "_task18_copy_probe", None)
                if (
                    copy_probe is not None and batch.is_extend_in_batch
                    and not process_last_batch_early and self.result_queue
                ):
                    previous, previous_result = self.result_queue[0]
                    batch_result = copy_probe.invoke(self, batch, previous, previous_result)
                else:
                    batch_result = self.run_batch(batch)
'''


def patch_method(text, name, replacements):
    function, = (node for node in ast.walk(ast.parse(text))
                 if isinstance(node, ast.FunctionDef) and node.name == name)
    lines = text.splitlines(keepends=True)
    begin, end = function.lineno - 1, function.end_lineno
    block = "".join(lines[begin:end])
    for anchor, replacement in replacements:
        if block.count(anchor) != 1:
            raise ValueError(f"Unexpected {name} anchor: {anchor!r}")
        block = block.replace(anchor, replacement, 1)
    return "".join(lines[:begin]) + block + "".join(lines[end:])


def render(source):
    if sha256(source).hexdigest() != SCHEDULER_SHA:
        raise ValueError("Unexpected scheduler source")
    text = source.decode()
    pop = "        def pop_and_process():\n"
    text = patch_method(text, "event_loop_overlap", [
        (pop, SETUP + pop),
        ("                batch_result = self.run_batch(batch)\n", LAUNCH_BATCH),
    ])
    launch = "        launch = self._on_step_launch(batch)\n"
    seq_lens = "                if self._confidence_budget_prepare is not None:\n"
    isolation = "                    with self._forward_isolation(batch, overlap=True):\n"
    worker = "                        # FIXME: pp is not compatible with overlap\n"
    relay = "                        # Deferred decode graph I/O owns this step's relay.\n"
    text = patch_method(text, "run_batch", [
        (launch, launch + '        copy_probe = getattr(self, "_task18_copy_probe", None)\n'),
        (seq_lens, '                if copy_probe is not None:\n'
                   '                    copy_probe.checkpoint("after_seq_lens")\n' + seq_lens),
        (isolation, '                    if copy_probe is not None:\n'
                    '                        copy_probe.checkpoint("after_resolve_inputs")\n' + isolation),
        (worker, '                        if copy_probe is not None:\n'
                 '                            copy_probe.checkpoint("before_worker")\n' + worker),
        (relay, '                        if copy_probe is not None:\n'
                '                            copy_probe.checkpoint("after_worker")\n' + relay),
    ])
    compile(text, "scheduler.py", "exec")
    return text


def stage(control, candidate):
    from stage_early_prefill import ACCEPTED, INPUTS, LAUNCH
    from stage_fuseep_batch_validation_formal import read_manifest
    from stage_graph_query_readback import stage as clone_formal

    proof = clone_formal(control, candidate, ACCEPTED, LAUNCH, INPUTS,
                         build_backend=None, run_label="copy-milestones")
    args = shlex.split((candidate / "launch.sh").read_text())
    model_mount = ":/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py:ro"
    model, = {Path(value[:-len(model_mount)]) for option, value in zip(args, args[1:])
              if option == "-v" and value.endswith(model_mount)}
    if sha256(model.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("Unexpected DeepSeek target-model source")
    suffix = ":/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py:ro"
    scheduler, = (Path(value[:-len(suffix)]) for option, value in zip(args, args[1:])
                  if option == "-v" and value.endswith(suffix))
    key = scheduler.resolve(strict=True).relative_to(candidate.resolve()).as_posix()
    if scheduler.is_symlink():
        raise ValueError("Refusing to overwrite a shared scheduler")
    scheduler.write_text(render(scheduler.read_bytes()))
    root = candidate / "runtime/copy-milestones"
    root.mkdir()
    probe = root / "copy_milestones.py"
    copyfile(Path(__file__).with_name(probe.name), probe)
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    entries[key] = sha256(scheduler.read_bytes()).hexdigest()
    entries[probe.relative_to(candidate).as_posix()] = sha256(probe.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items())))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "scheduler_relative_path": key, "scheduler_sha256": entries[key],
            "model_sha256": MODEL_SHA,
            "probe_sha256": sha256(probe.read_bytes()).hexdigest(), "formal_scoring_eligible": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
