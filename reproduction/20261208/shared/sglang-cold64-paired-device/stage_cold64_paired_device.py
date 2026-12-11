"""Add a bounded two-role profiler to the verified cold-64K host tracing entry."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import subprocess

from stage_cold64_extend_handoff import stage as stage_host
from stage_fuseep_batch_validation_formal import read_manifest


def add_profile(code):
    setup = "        def copy_ready(event):\n"
    collector = '''        pair_probe = None
        if trace_peer:
            from runpy import run_path

            root = "/task/paired-device"
            pair_probe = run_path(root + "/paired_extend_probe.py")["PairProbe"](trace_parallel, root)

'''
    invoke = "                batch_result = self.run_batch(batch)\n                # Fence result processing"
    instrumented = '''                if pair_probe is not None and handoff is not None:
                    batch_result = pair_probe.invoke(self.forward_ct + 1, batch, self.run_batch)
                else:
                    batch_result = self.run_batch(batch)
                # Fence result processing'''
    assert code.count(setup) == code.count(invoke) == 1
    result = code.replace(setup, collector + setup, 1).replace(invoke, instrumented, 1)
    compile(result, "scheduler.py", "exec")
    return result


def stage(control, candidate, accepted_hash, launch_hash, inputs_hash):
    proof = stage_host(control, candidate, accepted_hash, launch_hash, inputs_hash)
    scheduler = candidate / proof["scheduler_relative_path"]
    assert sha256(scheduler.read_bytes()).hexdigest() == proof["scheduler_sha256"]
    scheduler.write_text(add_profile(scheduler.read_text()))
    root = candidate / "runtime/paired-device"
    root.mkdir()
    probe = root / "paired_extend_probe.py"
    copyfile(Path(__file__).with_name(probe.name), probe)
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for changed in (scheduler, probe):
        entries[changed.relative_to(candidate).as_posix()] = sha256(changed.read_bytes()).hexdigest()
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    return {
        **proof,
        "host_only_scheduler_sha256": proof["scheduler_sha256"],
        "scheduler_sha256": entries[proof["scheduler_relative_path"]],
        "probe_sha256": entries[probe.relative_to(candidate).as_posix()],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate"):
        parser.add_argument(key, type=Path)
    for key in ("accepted_hash", "launch_hash", "inputs_hash"):
        parser.add_argument(key)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
