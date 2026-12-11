"""Rebind the admitted 64K replay with one bounded active-rank device profile."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import subprocess

from stage_cold64_extend_handoff import stage as stage_host
from stage_fuseep_batch_validation_formal import read_manifest


ACCEPTED = "940929e90a92fa11f5d5b028c4e0c7bcabdd0d28ddbd9d988f33ee48bc6b0e68"
LAUNCH = "03d34836142b0ea2dfed9bdf8a3653756cab9d88e12e3c5fd853b974e35b9e89"
INPUTS = "b655c7daf9c44bc9845061c2599cc4154de6537c290d10e6948423311b1f30af"


def install(code):
    init = "        def copy_ready(event):\n"
    setup = '''        early_prefill = None
        if trace_peer:
            from runpy import run_path

            root = "/task/early-prefill"
            early_prefill = run_path(root + "/early_prefill_probe.py")["EarlyPrefillProbe"](
                trace_parallel.dp_rank, trace_parallel.tp_rank, root)

'''
    call = "                batch_result = self.run_batch(batch)\n                # Fence result processing"
    wrapped = '''                if early_prefill is not None and batch.is_extend_in_batch:
                    running = self.running_batch.batch_size() if self.running_batch is not None else 0
                    batch_result = early_prefill.invoke(self.forward_ct + 1, batch, running, self.run_batch)
                else:
                    batch_result = self.run_batch(batch)
                # Fence result processing'''
    if code.count(init) != 1 or code.count(call) != 1:
        raise ValueError("Unexpected scheduler event loop anchors")
    changed = code.replace(init, setup + init, 1).replace(call, wrapped, 1)
    compile(changed, "scheduler.py", "exec")
    return changed


def stage(control, candidate):
    proof = stage_host(control, candidate, ACCEPTED, LAUNCH, INPUTS)
    scheduler = candidate / proof["scheduler_relative_path"]
    assert sha256(scheduler.read_bytes()).hexdigest() == proof["scheduler_sha256"]
    scheduler.write_text(install(scheduler.read_text()))
    root = candidate / "runtime/early-prefill"
    root.mkdir()
    probe = root / "early_prefill_probe.py"
    copyfile(Path(__file__).with_name(probe.name), probe)
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for changed in (scheduler, probe):
        entries[changed.relative_to(candidate).as_posix()] = sha256(changed.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items())))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {**proof, "scheduler_sha256": entries[proof["scheduler_relative_path"]],
            "early_prefill_probe_sha256": entries[probe.relative_to(candidate).as_posix()]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
