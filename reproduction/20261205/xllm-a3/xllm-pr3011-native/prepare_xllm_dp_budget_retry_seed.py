"""Add compile artifacts from the cold first warmup to the frozen xLLM seed."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys


def prepare(base, run, bundle, destination, engine_sha):
    stage_tools = base / "stage_triton_warmup_seed.py"
    sys.path.insert(0, str(base))
    from stage_triton_warmup_seed import copy_seed, read, safe_artifact

    compile_receipt = (
        run / "aisbench/compile_flagged_attempts/warmup_32768_try1/warmup_32768_validated.json"
    )
    original = read(base / "triton-seed/seed-manifest.json")
    first = read(compile_receipt)
    repeated = read(run / "aisbench/warmup_32768_validated.json")
    if (first["steady_activity_passed"]
            or not first["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
            or repeated["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]):
        raise ValueError("Expected a cold compile pass followed by a warm retry")
    hits = int(repeated["xllm_counters"]["delta"]["prefix_cache_hit_tokens_total"])
    if hits <= 0:
        raise ValueError("The repeated warmup did not show a positive prefix hit count")
    actual_sha = (run / "build.sha256").read_text().split()[0]
    if engine_sha != actual_sha:
        raise ValueError("The retained device run did not use this engine")

    destination.mkdir()
    runtime = destination / "runtime"
    runtime.mkdir()
    shutil.copyfile(bundle / "SHA256SUMS", runtime / "runtime.sha256")
    shutil.copyfile(stage_tools, destination / stage_tools.name)
    measured = copy_seed(run, compile_receipt, runtime, destination / "measured")
    for field in ("image", "indexer_cache_dtype", "architecture"):
        if original["identity"][field] != measured["identity"][field]:
            raise ValueError(f"The frozen and measured seeds differ in {field}")

    combined = destination / "triton-seed"
    shutil.copytree(base / "triton-seed", combined)
    for name, digest in original["files"].items():
        if sha256((combined / safe_artifact(name)).read_bytes()).hexdigest() != digest:
            raise ValueError(f"The frozen seed has a checksum mismatch: {name}")
    for name, digest in measured["files"].items():
        artifact = safe_artifact(name)
        if name in original["files"] and original["files"][name] != digest:
            raise ValueError(f"The warmup changed an existing frozen cache artifact: {name}")
        target = combined / artifact
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(destination / "measured" / artifact, target)
    combined_record = {
        **measured,
        "files": original["files"] | measured["files"],
        "group_member_paths": original["group_member_paths"] | measured["group_member_paths"],
    }
    (combined / "seed-manifest.json").write_text(json.dumps(combined_record, indent=2) + "\n")
    return {
        "frozen_seed_manifest_sha256": sha256((base / "triton-seed/seed-manifest.json").read_bytes()).hexdigest(),
        "retained_cold_compile_warmup_sha256": measured["warmup_validation_sha256"],
        "warm_retry_prefix_hit_tokens": hits,
        "added_compile_artifacts": len(measured["files"].keys() - original["files"].keys()),
        "combined_artifacts": len(combined_record["files"]),
        "engine_sha256": actual_sha,
        "combined_manifest_sha256": sha256((combined / "seed-manifest.json").read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "run", "bundle", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("engine_sha")
    args = parser.parse_args()
    print(json.dumps(prepare(args.base, args.run, args.bundle, args.destination, args.engine_sha), indent=2))
