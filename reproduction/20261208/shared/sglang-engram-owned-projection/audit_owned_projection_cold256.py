"""Check real Engram activation, fixed answers and the cold 256K paired score."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

QUALITY = "60233db9d2726a53717d5a802aadd25d2596a8a5e45557cfc4cb94838a0eaf96"
METRICS = ("aggregate_output_tokens_per_s", "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
HIT = re.compile(rb"\bTP(\d+)\b[^\n]*TASK18_ENGRAM_OWNED_PROJECTION rows=(\d+) dtype=torch.bfloat16")


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def arm(root, role, binding):
    spec = binding["arms"][role]
    run = (root / spec["directory"]).resolve(strict=True)
    assert run.is_relative_to(root)
    assert (run / "formal.exit").read_text().strip() == "0"
    assert hash_file(run / "launch.sh") == spec["launch_sha256"]
    assert hash_file(run / "inputs.sha256") == spec["manifest_sha256"]
    for source, digest in spec["engram_source_sha256"].items():
        assert hash_file(run / source) == digest
    assert hash_file(run / "fixed-answer-262144.json") == QUALITY
    file = run / "independent-cold256.json"
    data = json.loads(file.read_bytes())
    measured, = data["formal_metrics"]
    assert measured["status"] == "validated_actual_AISBench_requests_and_aggregates"
    assert (measured["input_tokens"], measured["output_tokens"], measured["configured_concurrency"],
            measured["successful_requests"]) == (262144, 1024, 16, 32)
    phases = {p["phase"]: p for p in data["phases"]}
    assert {key: p["valid_requests"] for key, p in phases.items()} == {"formal": 32, "warmup": 16}
    assert all(p["input_tokens"] == 262144 and p["output_tokens_per_request"] == 1024
               and not p["steady_activity"]["observed_activity"] for p in phases.values())
    accepted, = run.glob("runtime/results/sglang/*/accepted_phases.json")
    owners = [json.loads(s) for s in (accepted.parent / "ownership.jsonl").read_text().splitlines()]
    assert owners and all(x["own"] >= 16 and not x["foreign"] for x in owners)
    log = (run / "runtime/baseline/sglang/server.log").read_bytes()
    records = sorted({(int(rank), int(rows)) for rank, rows in HIT.findall(log)})
    if role == "candidate":
        assert records and all(0 <= rank < 16 and rows > 1024 for rank, rows in records), records
    else:
        assert not records, records
    return {"formal": {field: measured[field] for field in METRICS}, "fixed_answers_sha256": QUALITY,
            "formal_receipt_sha256": hash_file(accepted), "independent_receipt_sha256": hash_file(file),
            "server_log_sha256": sha256(log).hexdigest(), "ownership_samples": len(owners),
            "engram_projection_reuse_markers": [{"rank": r, "rows": n} for r, n in records],
            "frozen_dataset_sha256": {kind: hash_file(run / f"runtime/datasets/{kind}_input_262144.jsonl")
                                       for kind in ("formal", "warmup")}}


def audit(root, check_arm):
    binding = json.loads((root / "engram-cold256-pair.json").read_bytes())
    if check_arm:
        return arm(root, check_arm, binding)
    arms = {role: arm(root, role, binding) for role in ("control", "candidate")}
    assert arms["control"]["frozen_dataset_sha256"] == arms["candidate"]["frozen_dataset_sha256"]
    left, right = (x["formal"] for x in arms.values())
    return {"scope": "Same-host cold 256K, C16 and 1024 outputs. Only Engram projection reuse differs.",
            "arms": arms, "candidate_minus_control": {k: right[k] - left[k] for k in METRICS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check-arm", choices=("candidate", "control"))
    args = parser.parse_args()
    print(json.dumps(audit(args.root.resolve(strict=True), args.check_arm), indent=2, allow_nan=False))
