"""Use each formal AllReduce configuration for one-stream DSpark diagnostics."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from stage_cold64_greedy_replay import CONTROL, DIAGNOSTIC, INPUTS, LAUNCH, NEXT, START, fixtures
from stage_cold64_row_scatter_formal import stage
from stage_fuseep_batch_validation_formal import digest, read_manifest


FILES = ("probe_cold64_greedy_replay.py", "probe_cold64_verify_prefix.py")


def prepare(control, destination, scoped):
    proof = stage(control, destination, CONTROL, LAUNCH, INPUTS, row_scatter=False,
                  scoped_all_reduce=scoped)
    directory = destination / "runtime/greedy-replay"
    directory.mkdir()
    for name in FILES:
        shutil.copy2(Path(__file__).with_name(name), directory / name)
    fixture = directory / "fixtures.json"
    fixture.write_text(json.dumps(fixtures(control)))
    shell = destination / "run_sglang_a3_tail_formal.sh"
    text = shell.read_text()
    begin, end = text.index(START), text.index(NEXT)
    assert text.count(START) == text.count(NEXT) == 1 and begin < end
    assert DIAGNOSTIC.count(FILES[0]) == 1
    shell.write_text(text[:begin] + DIAGNOSTIC.replace(FILES[0], FILES[1]) + text[end:])
    manifest = destination / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (*[directory / name for name in FILES], fixture, shell):
        entries[path.relative_to(destination).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    subprocess.run(["bash", "-n", str(shell)], check=True)
    subprocess.run(["sha256sum", "-c", "--strict", "--quiet", manifest.name], cwd=destination, check=True)
    return {**proof, "scope": "Direct-DP cold 128-token DSpark replay outside formal scoring.",
            "workload_sha256": digest(directory / FILES[1])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--scoped", action="store_true")
    a = p.parse_args()
    print(json.dumps(prepare(a.control.resolve(strict=True), a.destination.resolve(strict=True), a.scoped),
                     indent=2))
