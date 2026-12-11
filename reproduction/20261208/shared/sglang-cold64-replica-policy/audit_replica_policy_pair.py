"""Recompute the paired cold-64K client metrics and verify actual formal hits."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import mean, quantiles


HIT = re.compile(rb"TASK18_SAME_DP_REPLICA_HIT rank=(\d+) layer=(\d+) hit=(\d+) wall_ns=(\d+)")


def arm(job, role, reader):
    stage = Path((job / f"{role}.path").read_text().strip()).resolve(strict=True)
    stage.relative_to(job)
    if (stage / "formal.exit").read_text().strip() != "0":
        raise ValueError(f"{role} benchmark did not qualify")
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    source = json.loads(accepted.read_bytes())
    checks = {row["phase"]: row for row in source["phase_checks"] if row["input_tokens"] == 65536}
    for phase, count in (("warmup", 16), ("formal", 32)):
        row = checks[phase]
        if ((row["successful"], row["output_tokens"], row["max_concurrency"]) != (count, 1024, 16) or
                row["steady_activity"]["observed_activity"] or not row["exact_actual_inputs_match_shared_dataset"]):
            raise ValueError(f"{role} has an invalid {phase} fixture")
    timeline = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    requests, accepted_sha = reader(accepted, timeline, 65536)
    start = min(x[0] for x in requests.values())
    wall = max(x[-1] for x in requests.values()) - start
    ttft = [(x[1] - x[0]) * 1000 for x in requests.values()]
    tpot = [(x[-1] - x[1]) * 1000 / 1023 for x in requests.values()]
    timing = checks["formal"]["SQLite_timestamp_contract"]
    if abs(timing["duration_s"] - wall) > 0.001:
        raise ValueError("Independent wall time disagrees with the retained receipt")
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    hits = {}
    for r, layer, number, stamp in HIT.findall(log):
        offset = int(stamp) / 1e9 - timing["SQLite_first_request_wall"]
        if 0 <= offset <= wall:
            hits.setdefault(int(layer), set()).add(int(r))
    result = {"accepted_sha256": accepted_sha,
              "fixed_answer_sha256": sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest(),
              "server_log_sha256": sha256(log).hexdigest(), "tps": 32768 / wall,
              "wall_s": wall, "mean_ttft_ms": mean(ttft), "p99_ttft_ms": quantiles(ttft, n=100, method="inclusive")[98],
              "mean_tpot_ms": mean(tpot), "p99_tpot_ms": quantiles(tpot, n=100, method="inclusive")[98],
              "formal_policy_ranks_by_layer": {layer: sorted(ranks) for layer, ranks in hits.items()}}
    return requests, result


def audit(job, tools):
    if (job / "pair.exit").read_text().strip() != "0":
        raise ValueError("The paired run is incomplete")
    official_reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    control, a = arm(job, "control", official_reader)
    candidate, b = arm(job, "candidate", official_reader)
    if (len(control) != 32 or control.keys() != candidate.keys() or
            a["fixed_answer_sha256"] != b["fixed_answer_sha256"]):
        raise ValueError("Paired request sets or fixed answers differ")
    initial = [set(sorted(rows, key=lambda key: rows[key][0])[:16]) for rows in (control, candidate)]
    if initial[0] != initial[1]:
        raise ValueError("Paired initial waves differ")
    active_layers = {row["layer"] for row in json.loads((job / "policy.json").read_bytes())["rules"]}
    if (a["formal_policy_ranks_by_layer"] or set(b["formal_policy_ranks_by_layer"]) != active_layers or
            any(ranks != list(range(16)) for ranks in b["formal_policy_ranks_by_layer"].values())):
        raise ValueError("Formal load did not prove the expected same-DP policy scope")
    return {"scope": "Same-host paired cold-64K run. Candidate changes existing replica assignment in the "
                     "calibrated 8192-token four-DP shape. Latency is independently recomputed from retained SQLite.",
            "matched_requests": 32, "matched_initial_wave": 16, "control": a, "candidate": b,
            "candidate_relative_tps_percent": (b["tps"] / a["tps"] - 1) * 100}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "tools"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
