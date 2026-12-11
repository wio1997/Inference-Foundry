"""Sample the DSpark worker source that synchronously receives the scheduled batch."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from stage_copy_milestones import patch_method, stage as stage_boundaries


WORKER_SHA = "2e4c80195e0a779610711db005255c0732b8e166d77b85185a04d07138f6db71"
WORKER_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py"


def sample(stage, indent):
    return (f"{indent}if copy_checkpoint is not None:\n"
            f"{indent}    copy_checkpoint({stage!r})\n")


def render_worker(source):
    if sha256(source).hexdigest() != WORKER_SHA:
        raise ValueError("Unexpected DSpark worker source")
    idle = "        if batch.forward_mode.is_idle():\n"
    return_idle = "            return self._decode_idle_result(on_publish=on_publish)\n"
    placement = "        placement = self._kv_injector.place_prefill(batch)\n"
    after_target = "        # BCG replay skips model-side Python, so re-evaluate the same pure predicate.\n"
    tp_sync = "        self._tp_sync.sync(SpecTpSyncSite.DSPARK_TARGET, next_token_ids)\n"
    after_inject = "        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.\n"
    code = patch_method(source.decode(), "_forward_prefill", [
        (idle, '        copy_checkpoint = getattr(batch, "_task18_previous_copy_checkpoint", None)\n'
               + sample("prefill_entry", "        ") + idle),
        (return_idle, sample("idle_after_target", "            ") + return_idle),
        (placement, placement + sample("prefill_after_kv_placement", "        ")),
        (after_target, sample("prefill_after_target", "        ") + after_target),
        (tp_sync, tp_sync + sample("prefill_after_target_tp_sync", "        ")),
        (after_inject, sample("prefill_after_draft_kv_inject", "        ") + after_inject),
    ])
    compile(code, WORKER_MOUNT, "exec")
    return code


def render_probe(source):
    tree = ast.parse(source)
    observe, = (node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == "observe_layer")
    lines = source.splitlines(keepends=True)
    del lines[observe.lineno - 1:observe.end_lineno + 1]
    for line in ("from contextlib import ExitStack\n", "from functools import partial\n",
                 "    layers_to_sample = (0, 1, 4, 9, 14, 19, 24, 29, 34, 39)\n"):
        lines.remove(line)
    code = "".join(lines)
    begin = code.index("        try:\n            with ExitStack() as restore:\n")
    end = code.index("\n        row = {", begin)
    code = code[:begin] + '''        if hasattr(batch, "_task18_previous_copy_checkpoint"):
            raise ValueError("Batch already has a copy probe")
        batch._task18_previous_copy_checkpoint = self.checkpoint
        try:
            self.checkpoint("before_run_batch")
            current_result = scheduler.run_batch(batch)
            self.checkpoint("after_run_batch")
        finally:
            del batch._task18_previous_copy_checkpoint
            self.event = None
''' + code[end:]
    code = code.replace("def __init__(self, root, dp, tp, layers):", "def __init__(self, root, dp, tp):")
    code = code.replace("        self.layers = layers\n", "")
    compile(code, "copy_milestones.py", "exec")
    return code


def stage(control, candidate, native_worker):
    from stage_fuseep_batch_validation_formal import read_manifest

    worker = render_worker(native_worker.read_bytes())
    proof = stage_boundaries(control, candidate)
    scheduler = candidate / proof["scheduler_relative_path"]
    probe = candidate / "runtime/copy-milestones/copy_milestones.py"
    overlay = candidate / "overlay/task18_dspark_worker_v2.py"
    launch = candidate / "launch.sh"
    review = candidate / "launch-review.json"
    scheduler_template = scheduler.read_text()
    layer_binding = "                self.tp_worker.model_runner.model.model.layers,\n"
    assert scheduler_template.count(layer_binding) == 1
    scheduler_template = scheduler_template.replace(layer_binding, "", 1)
    compile(scheduler_template, scheduler.name, "exec")
    scheduler.write_text(scheduler_template)
    probe.write_text(render_probe(probe.read_text()))
    overlay.write_text(worker)

    args = shlex.split(launch.read_text())
    assert not any(arg.endswith(f":{WORKER_MOUNT}:ro") for arg in args)
    entry = args.index("--entrypoint")
    args[entry:entry] = ["-v", f"{overlay.resolve()}:{WORKER_MOUNT}:ro"]
    launch.write_text(shlex.join(args) + "\n")
    launcher_hash = sha256(launch.read_bytes()).hexdigest()
    metadata = json.loads(review.read_bytes())
    metadata["formal_launch_sha256"] = launcher_hash
    review.write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for file in (scheduler, probe, overlay, launch, review):
        entries[file.relative_to(candidate).as_posix()] = sha256(file.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{value}  {name}\n" for name, value in sorted(entries.items())))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof,
            "scheduler_sha256": entries[proof["scheduler_relative_path"]],
            "probe_sha256": sha256(probe.read_bytes()).hexdigest(),
            "candidate_launch_sha256": launcher_hash,
            "source_worker_sha256": WORKER_SHA,
            "mounted_worker_sha256": sha256(overlay.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    params = vars(parser.parse_args())
    native_worker = Path(__file__).with_name("native_dspark_worker_v2.py")
    print(json.dumps(stage(**params, native_worker=native_worker), indent=2))
