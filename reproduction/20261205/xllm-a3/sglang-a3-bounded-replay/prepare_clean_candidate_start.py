"""Use a clean Triton startup for a pending arm whose control started clean."""

import argparse
import hashlib
import json
from pathlib import Path


RUNNER = "run_sglang_a3_tail_formal.sh"
BASE_SHA256 = "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def configure(pair):
    control, candidate = (Path((pair / f"{arm}.path").read_text().strip()).resolve(strict=True)
                          for arm in ("control", "candidate"))
    for arm in (control, candidate):
        arm.relative_to(pair)
    if (pair / "pair.phase").read_text().strip() != "running-cold256-interval-1":
        raise ValueError("Expected the active cold-256K control arm")
    if any((candidate / f"formal.{kind}").exists() for kind in ("pid", "phase", "exit")):
        raise ValueError("The candidate has already started")
    if (pair / "warmup-compiler-seed.json").exists() or (control / "compile-seed.json").exists():
        raise ValueError("The control used a previous serving process's cache")
    reports = list((control / "runtime/results/sglang").glob("*/accepted_phases.json"))
    if any(json.loads(path.read_bytes())["formal_metrics"] for path in reports):
        raise ValueError("The control is already beyond the pre-candidate preparation window")

    runner = candidate / RUNNER
    before = runner.read_bytes()
    if digest(before) != BASE_SHA256 or before.count(b"previous=${6:-}\n") != 1:
        raise ValueError("The pending formal runner differs from the reviewed input")
    after = before.replace(b"previous=${6:-}\n", b"previous=\n")
    manifest = candidate / "inputs.sha256"
    hashes = manifest.read_text()
    entry = f"{BASE_SHA256}  {RUNNER}\n"
    if hashes.count(entry) != 1:
        raise ValueError("The runner does not have exactly one measured manifest entry")
    runner_tmp = runner.with_suffix(".sh.next")
    manifest_tmp = manifest.with_suffix(".sha256.next")
    runner_tmp.write_bytes(after)
    manifest_tmp.write_text(hashes.replace(entry, f"{digest(after)}  {RUNNER}\n"))
    runner_tmp.replace(runner)
    manifest_tmp.replace(manifest)
    print(json.dumps({"original_runner_sha256": BASE_SHA256, "candidate_runner_sha256": digest(after),
                      "candidate_inputs_manifest_sha256": digest(manifest.read_bytes()),
                      "candidate_reuses_prior_compile_cache": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    args = parser.parse_args()
    configure(args.pair.resolve(strict=True))
