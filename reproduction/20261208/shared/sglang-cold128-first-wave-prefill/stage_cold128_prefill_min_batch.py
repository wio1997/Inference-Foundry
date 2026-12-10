"""Clone the admitted dynamic-tokenizer arm and set the minimum Decode batch."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from stage_fuseep_batch_validation_formal import digest, immutable_inputs, read_manifest


REFERENCE_MANIFEST = "d375a22e6783b3b458ee1c76fbf56b4ccbb24da521539259a60fd66daf7e2a01"
REFERENCE_LAUNCH = "f5745fed4c08ea5c78d69b4c1598ddf1b24599811996b97df9adbba4de41ab62"
REFERENCE_QUALITY = "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a"
ROUTER = Path("runtime/refill_route/balanced_refill.py")
REFERENCE_ROUTER = "e85083c8c667e8868575b59546cc25f4e43a5fd9dd358cde151427787396117b"
SETTING = "--prefill-decode-interval-min-bs"
MIN_DECODE_BATCH = 2


def stage(reference, candidate):
    assert (reference / "formal.exit").read_text().strip() == "0"
    assert digest(reference / "inputs.sha256") == REFERENCE_MANIFEST
    assert digest(reference / "launch.sh") == REFERENCE_LAUNCH
    assert digest(reference / "fixed-answer-131072.json") == REFERENCE_QUALITY
    assert digest(reference / ROUTER) == REFERENCE_ROUTER
    assert not any(candidate.iterdir())

    original = shlex.split((reference / "launch.sh").read_text())
    engine = shlex.split(original[-1])
    assert "--enable-dynamic-batch-tokenizer" in engine and SETTING not in engine
    assert engine[engine.index("--prefill-decode-interval") + 1] == "1"
    key = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (Path(value.removeprefix(key)).relative_to("/task") for value in original if value.startswith(key))
    output = Path(json.loads((reference / "runtime" / plan).read_bytes())["output_dir"]).relative_to("/task")
    inputs, seeds = immutable_inputs(reference, candidate, original, output)

    launch = original.copy()
    name = f"task18-sglang-cold128-prefill-minbs-{candidate.name.rsplit('.', 1)[-1]}"
    launch[launch.index("--name") + 1] = name
    label_index, = (i for i, value in enumerate(launch) if value.startswith("task18.run="))
    launch[label_index] = f"task18.run={name}"
    for i, argument in enumerate(original[1:], 1):
        if original[i - 1] != "-v":
            continue
        host, dest, *mode = argument.split(":")
        source = Path(host)
        if not source.is_relative_to(reference):
            continue
        relocated = candidate / source.relative_to(reference)
        if source.is_dir():
            relocated.mkdir(parents=True, exist_ok=True)
        relocated.resolve(strict=True).relative_to(candidate)
        launch[i] = ":".join((str(relocated), dest, *mode))
    launch[-1] = f"{original[-1]} {SETTING} {MIN_DECODE_BATCH}"
    assert shlex.split(launch[-1]) == engine + [SETTING, str(MIN_DECODE_BATCH)]
    (candidate / "name").write_text(name + "\n")
    launcher = candidate / "launch.sh"
    launcher.write_text(shlex.join(launch) + "\n")
    review = candidate / "launch-review.json"
    options = json.loads(review.read_bytes())
    options["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(options, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for key in ("name", "launch.sh", "launch-review.json"):
        entries[key] = digest(candidate / key)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))

    (candidate / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    assert digest(candidate / ROUTER) == REFERENCE_ROUTER
    return {"scope": "Same image, frozen inputs, runtime code and configured layout. Only the native minimum Decode batch differs.",
            "argument": SETTING, "candidate": MIN_DECODE_BATCH, "reference": 0,
            "router_sha256": REFERENCE_ROUTER,
            "candidate_launch_sha256": digest(launcher), "frozen_inputs_copied": inputs, "compile_seed_files": seeds}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "candidate"):
        cli.add_argument(arg, type=Path)
    print(json.dumps(stage(**{k: v.resolve(strict=True) for k, v in vars(cli.parse_args()).items()}), indent=2))
