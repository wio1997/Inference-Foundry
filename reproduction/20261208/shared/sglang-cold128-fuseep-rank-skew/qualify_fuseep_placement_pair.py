"""Bind a cold-128K pair to real target and draft expert weight receipts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from stage_cold128_fuseep_rank_skew import PINS, copy_startup_cache, prepare


PROFILE = 131072
TARGETS = {"aggregate_output_tokens_per_s": 234.37353219265984, "ttft_mean_ms": 16388.066666666666,
           "ttft_p99_ms": 36559.46666666667, "tpot_mean_ms": 40.53333333333333, "tpot_p99_ms": 78.73333333333333}
FROZEN_SOURCE = "7c67f0617044ff416e63db73fe772e818a552a90"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage(reference, candidate, control, analysis):
    evaluated = json.loads((analysis / "placement-evaluation.json").read_bytes())
    placement = analysis / "candidate-placement.json"
    assert evaluated["candidate_placement_sha256"] == digest(placement)
    assert evaluated["policy_commit"] == FROZEN_SOURCE
    assert evaluated["skew_summary_sha256"] == digest(analysis / "calibration-receipts.json")
    changes = {layer: row["changed_slots"] for layer, row in evaluated["layers"].items() if row["changed_slots"]}
    if not changes:
        raise ValueError("Offline calibration retained the incumbent layout")
    candidate_launch = prepare(reference, candidate, placement=placement)
    assert candidate_launch["changed_slots_by_layer"] == changes
    control_launch = prepare(reference, control)
    for arm, launch in ((candidate, candidate_launch), (control, control_launch)):
        assert launch["observer_sha256"] is None
        assert launch["wrapper_before_sha256"] == launch["wrapper_after_sha256"]
        launch["reused_bootstrap_compile_files"] = copy_startup_cache(arm, reference)
    return {"candidate": candidate_launch, "control": control_launch,
            "placement_evaluation_sha256": digest(analysis / "placement-evaluation.json")}


def verify_mapping(root, expected):
    output = root / "runtime" / expected["mapping_audit_dir"]
    fingerprints = {}
    for rank in range(16):
        target = output / f"mapping_audit_rank{rank}.json"
        draft = output / f"mapping_draft_audit_rank{rank}.json"
        t, d = (json.loads(p.read_bytes()) for p in (target, draft))
        assert t["status"] == "ACTUAL_PREPROCESS_LOAD_CONTENT_AND_DYNAMIC_GRAPH_LOOKUP_PASS"
        assert d["status"] == "ACTUAL_DRAFT_LOAD_MAPPING_EXCLUSION_PASS"
        assert t["ep_rank"] == t["global_rank"] == d["ep_rank"] == d["global_rank"] == rank
        assert t["mapping_sha256"] == d["mapping_sha256"] == expected["mapping_sha256"]
        assert (t["target_layers"], t["routed_slots_per_rank"], t["allcontent_eq_count"]) == (40, 25, 9000)
        assert t["changed_input_graph_layers"] == list(range(40))
        assert d["drafts"] and all(row["loads"] > 0 and not row["uses_expert_location"] for row in d["drafts"])
        fingerprints[target.name] = digest(target)
        fingerprints[draft.name] = digest(draft)
    return fingerprints


def qualify(root, receipt, expected):
    assert (root / "formal.exit").read_text().strip() == "0"
    assert digest(root / "fixed-answer-131072.json") == PINS["fixed-answer-131072.json"]
    fingerprints = verify_mapping(root, expected)
    exported = json.loads(receipt.read_bytes())
    scored, = exported["formal_metrics"]
    assert (scored["input_tokens"], scored["output_tokens"], scored["requests"],
            scored["successful_requests"], scored["configured_concurrency"]) == (PROFILE, 1024, 32, 32, 16)
    assert {(phase["phase"], phase["valid_requests"]) for phase in exported["phases"]} == {("warmup", 16), ("formal", 32)}
    accepted, = (root / "runtime/results/sglang").glob("*/accepted_phases.json")
    checks = json.loads(accepted.read_bytes())["phase_checks"]
    clock, = (phase["SQLite_timestamp_contract"] for phase in checks
              if phase["phase"] == "formal" and phase["input_tokens"] == PROFILE)
    log = (root / "runtime/baseline/sglang/server.log").read_bytes()
    hit_ranks = {rank for rank, _, ns in
                 (map(int, match) for match in re.findall(rb"TASK18_DP_SYNC_SHM rank=(\d+) calls=(\d+) wall_ns=(\d+)", log))
                 if clock["SQLite_first_request_wall"] <= ns / 1e9 <= clock["SQLite_last_request_wall"]}
    assert hit_ranks == set(range(16))
    return {"accepted_sha256": digest(accepted), "fixed_answer_sha256": PINS["fixed-answer-131072.json"],
            "formal_shared_scheduler_ranks": sorted(hit_ranks), "weight_receipt_sha256": fingerprints,
            "mapping_sha256": expected["mapping_sha256"], "sqlite_receipt_sha256": digest(receipt),
            "metrics": {name: scored[name] for name in TARGETS}}


def compare(job):
    launch = json.loads((job / "launch-contrast.json").read_bytes())
    results = {name: qualify(Path((job / f"{name}.path").read_text().strip()), job / f"{name}-qualified-sqlite.json",
                             launch[name]) for name in ("candidate", "control")}
    for result in results.values():
        result["target_pass"] = {
            key: (value >= TARGETS[key] if key == "aggregate_output_tokens_per_s" else value <= TARGETS[key])
            for key, value in result["metrics"].items()
        }
    delta = {name: results["candidate"]["metrics"][name] - results["control"]["metrics"][name] for name in TARGETS}
    return {"scope": "An uninstrumented same-host placement-only pair with identical model and request contract.",
            "thresholds": TARGETS, "delta_candidate_minus_control": delta, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "compare"))
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    result = stage(*(path.resolve(strict=True) for path in args.paths)) if args.action == "stage" else compare(args.paths[0])
    print(json.dumps(result, indent=2, allow_nan=False))
