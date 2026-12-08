"""Copy only Triton products created during an uncontended, retained warmup."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil


CACHE = Path("sglang_ascops53clamp/cache/triton")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed(before, after, retained):
    if (before / "formal.exit").read_text().strip() == "0":
        raise ValueError("An already qualified control does not need an interrupted-run recovery")
    for stage in (before, after):
        if not (stage / "launch.sh").is_file():
            raise ValueError("Both serving launches must already be staged")
    original_flags, retry_flags = (shlex.split((stage / "launch.sh").read_text())[-1] for stage in (before, after))
    if original_flags != retry_flags:
        raise ValueError("The recovery changed the serving flags")

    retained.relative_to(before / "runtime/results")
    ownership = [json.loads(line) for line in (retained / "ownership.jsonl").read_text().splitlines() if line]
    if (not ownership or not ownership[0]["tag"].endswith("_before") or not ownership[-1]["tag"].endswith("_after")
            or any(row["foreign"] or row["own"] != 17 for row in ownership)):
        raise ValueError("Warmup device ownership was not consistent")
    raw = json.loads((retained / "raw_validation.json").read_bytes())
    if ((raw["phase"], raw["successful"], raw["output_tokens"], raw["max_concurrency"]) != ("warmup", 16, 1024, 16)
            or not raw["exact_actual_inputs_match_shared_dataset"]):
        raise ValueError("Warmup did not use the exact frozen inputs")
    activity_path = retained / f'{raw["input_tokens"]}_warmup_steady_activity.json'
    activity = json.loads(activity_path.read_bytes())
    if not activity["new_files"] or activity["removed_files"] or activity["modified_files"]:
        raise ValueError("Expected only newly created compiler products")
    timing = [json.loads(line) for line in (retained / "phase_boundaries.jsonl").read_text().splitlines() if line]
    cutoff, = (row["wall_epoch_seconds"] for row in timing if row["stage"] == "after_CLI")

    files = {}
    for name in activity["new_files"]:
        relative = Path(name)
        if not relative.is_relative_to(CACHE) or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unexpected compiler cache path: {name}")
        source = before / "runtime" / relative
        source.resolve(strict=True).relative_to(before / "runtime" / CACHE)
        if source.is_symlink() or not source.is_file() or source.stat().st_mtime > cutoff:
            raise ValueError(f"Compiler product changed after the trusted warmup: {source.name}")
        target = after / "runtime" / relative
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError(f"Retry already has a different product: {target.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files[name] = checksum(target)

    for name in files:
        record = after / "runtime" / name
        if not record.name.startswith("__grp__"):
            continue
        for child, location in json.loads(record.read_bytes())["child_paths"].items():
            expected = PurePosixPath("/task") / Path(name).parent / child
            if Path(child).name != child or PurePosixPath(location) != expected or not record.with_name(child).is_file():
                raise ValueError(f"Incomplete compiler group: {record.name}")
    return {"copied_files": files, "warmup_activity_sha256": checksum(activity_path),
            "warmup_input_receipt_sha256": checksum(retained / "raw_validation.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "retry", "retained_warmup"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    paths = (args.source, args.retry, args.retained_warmup)
    print(json.dumps(seed(*(p.resolve(strict=True) for p in paths)), indent=2))
