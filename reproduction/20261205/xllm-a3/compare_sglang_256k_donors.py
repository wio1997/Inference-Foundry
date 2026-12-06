"""Compare the four audited 256K recipes crossing Engram and FuseEP."""

import argparse
import hashlib
import json
from pathlib import Path

from compare_task18_four_tiers import formal_metric
from export_xllm_formal_timeline import client_windows


def read_arm(path):
    source = path.read_bytes()
    body = json.loads(source)
    audit = body.get("audited", body)
    metrics, = (r for r in audit["formal_metrics"] if r["input_tokens"] == 262144)
    assert audit["engine"] == "sglang"
    score = formal_metric(metrics, 262144)
    phase = {r["phase"]: r for r in audit["phases"] if r["input_tokens"] == 262144}
    assert phase["warmup"]["valid_requests"] == 16 and phase["formal"]["valid_requests"] == 32
    assert all(not row["steady_activity"]["observed_activity"] for row in phase.values())
    assert all(row["peak_client_concurrency"] == 16 for row in phase.values())
    times = phase["formal"]["timestamps_s"]
    windows = client_windows(times)["nonoverlapping_wall_seconds"]
    return {"run_id": audit["run_id"], "receipt_sha256": hashlib.sha256(source).hexdigest(),
            "metrics": score, "wall_components_s": windows}


def compare(baseline, engram, fuseep, both):
    arms = {"baseline": baseline, "engram_only": engram, "fuseep_only": fuseep, "both": both}
    throughput = {label: arm["metrics"]["aggregate_output_tokens_per_s"] for label, arm in arms.items()}
    if len({arm["run_id"] for arm in arms.values()}) != len(arms):
        raise ValueError("Each arm must have a distinct audited run")
    return {"scope": "Single observed run per arm, C16 262144→1024, 16 warmup and 32 formal. No run-to-run variance estimate.",
            "arms": arms, "best_observed_arm": max(throughput, key=throughput.get),
            "output_tps_change_vs_baseline_percent": {k: (v / throughput["baseline"] - 1) * 100 for k, v in throughput.items()},
            "multiplicative_interaction_percent": 100 * (
                throughput["both"] * throughput["baseline"] / (throughput["engram_only"] * throughput["fuseep_only"]) - 1
            )}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("baseline", "engram", "fuseep", "both"):
        parser.add_argument(arm, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(*(read_arm(getattr(args, k)) for k in ("baseline", "engram", "fuseep", "both"))), indent=2))
