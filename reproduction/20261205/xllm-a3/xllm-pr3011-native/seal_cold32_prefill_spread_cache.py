"""Seal Triton outputs from both excluded windows of the 5.5 GiB xLLM replay."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import sys

ENGINE = "44aabc39a1bf4f79afa3a430baa14e8f018b74cddff004c9b3c3ea55fca3b7b8"
IMAGE = "sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c"
OVERLAYS = {
    "mega-moe-eager-overlay.sha256": "76964d1b98b3fa3c8b1431db389297a7f7c9ce841ac535b672c9006198ef5001",
    "engram-eager-gate-overlay.sha256": "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603",
}


def prepare(pair, seed_base, sealer, target):
    if (pair / "pair.exit").read_text().strip() != "1":
        raise ValueError("Expected the prior compile-excluded pair to be terminal")
    stage = Path((pair / "arm-1-stage.path").read_text().strip()).resolve(strict=True)
    run = Path((stage / "run.path").read_text().strip()).resolve(strict=True)
    if (run / "build.sha256").read_text().split()[0] != ENGINE:
        raise ValueError("Unexpected source engine")
    for filename, digest in OVERLAYS.items():
        if (run / filename).read_text().strip() != digest:
            raise ValueError(f"Unexpected model overlay for {filename}")
    if any("5905580032" not in (run / f"rank-{i}.argv").read_text() for i in range(16)):
        raise ValueError("Actual ranks did not all use the intended KV budget")
    source = run / "aisbench"
    if json.loads((source / "measurement_scope.json").read_text())["image_id"] != IMAGE:
        raise ValueError("Unexpected xLLM image")
    files = {
        "warmup": source / "warmup_32768_validated.json",
        "first_formal": source / "compile_flagged_attempts/formal_32768_try1/formal_32768_validated.json",
        "second_formal": source / "formal_32768_validated.json",
    }
    sys.path.insert(0, str(seed_base.resolve(strict=True)))
    helpers = run_path(str(sealer.resolve(strict=True)))
    kernel_counts = {}
    prefix_hits = {}
    for phase, file in files.items():
        record = json.loads(file.read_text())
        request = record["request"]
        count = 16 if phase == "warmup" else 32
        if (request["successful"], request["input_tokens"], request["output_tokens"], request["max_concurrency"]) != (
            count, 32768, 1024, 16
        ):
            raise ValueError(f"Unexpected traffic in {phase}")
        if not request["exact_actual_inputs_match_shared_dataset"]:
            raise ValueError(f"The compiler source uses different request data in {phase}")
        counters = record["xllm_counters"]
        prefix_hits[phase] = int(Decimal(counters["delta"]["prefix_cache_hit_tokens_total"]))
        if phase != "second_formal" and not counters["zero_prefix_hits_with_expected_admissions"]:
            raise ValueError(f"The warmup or first scoring attempt was not cold: {phase}")
        activity = record["changed_compile_artifacts"]
        if record["steady_activity_passed"] != (phase == "warmup"):
            raise ValueError(f"Unexpected stage eligibility in {phase}")
        members = [helpers["safe_artifact"](name) for name in activity]
        if not all((run / member).is_file() for member in members):
            raise ValueError(f"Missing compiler artifact from {phase}")
        kernel_counts[phase] = dict(Counter(member.name for member in members if member.suffix == ".npubin"))

    base_identity = helpers["runtime_identity"](seed_base / "runtime", IMAGE, "int8")
    original = json.loads((seed_base / "triton-seed/seed-manifest.json").read_text())
    if base_identity != original["identity"]:
        raise ValueError("The baseline seed runtime has changed")
    helpers["seal_compiler_cache"](run, base_identity, files, target)
    seeded = json.loads((target / "seed-manifest.json").read_text())
    print(json.dumps({
        "engine_sha256": ENGINE,
        "kv_budget_bytes": 5905580032,
        "source_phase_sha256": seeded["source_phase_sha256"],
        "kernel_objects_by_phase": kernel_counts,
        "source_prefix_hit_tokens_by_phase": prefix_hits,
        "seed_manifest_sha256": sha256((target / "seed-manifest.json").read_bytes()).hexdigest(),
        "groups": len(seeded["group_member_paths"]),
        "files": len(seeded["files"]),
        "scope": "Compiler objects only. No request or KV state is carried over. Neither formal source window is eligible for scoring.",
    }, indent=2), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair", "seed_base", "sealer", "target"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
