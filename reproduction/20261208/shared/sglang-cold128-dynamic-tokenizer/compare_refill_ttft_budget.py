"""Estimate the isolated TTFT impact of restoring the matched slowest refill."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean, quantiles


def compare(baseline, candidate, identity, formal_reader, timeline_reader, joint_targets):
    identity_source = identity.read_bytes()
    context = json.loads(identity_source)
    slowest = context["slowest_dynamic_refill"]["request_sha256"]
    formal = run_path(str(formal_reader))["formal"]
    load_times = run_path(str(timeline_reader))["load_times"]
    previous, baseline_digest = formal(baseline, load_times, 131072)
    current, candidate_digest = formal(candidate, load_times, 131072)
    assert (baseline_digest, candidate_digest) == (context["baseline_accepted_phases_sha256"],
                                                    context["dynamic_accepted_phases_sha256"])
    assert previous.keys() == current.keys() and len(current) == 32
    metrics = next(row["metrics"] for row in json.loads(joint_targets.read_bytes())["profiles"]
                   if row["input_tokens"] == 131072)
    limits = {key: metrics[f"ttft_{key}_ms"]["fusion_target"] / 1000 for key in ("mean", "p99")}
    first_wave = set(sorted(current, key=lambda k: current[k][0])[:16])
    ttft = {key: times[1] - times[0] for key, times in current.items()}

    def summarize(values):
        return {"mean_s": mean(values), "p99_s": quantiles(values, n=100, method="inclusive")[98]}

    observed = summarize(ttft.values())
    for key in limits:
        assert abs(observed[f"{key}_s"] - metrics[f"ttft_{key}_ms"]["fusion_measured"] / 1000) < 0.001
    restored = ttft | {slowest: previous[slowest][1] - previous[slowest][0]}
    return {
        "source_sha256": {"identity": sha256(identity_source).hexdigest(),
                         "baseline": baseline_digest, "dynamic": candidate_digest},
        "scope": "Hold all other 31 TTFTs fixed and replace the matched worst refill TTFT with its old control value; no counterfactual scheduler feedback modeled.",
        "request_sha256": slowest, "observed": observed, "fixed_one_request": summarize(restored.values()),
        "targets": {"mean_s": limits["mean"], "p99_s": limits["p99"]},
        "requests_above_p99_target": {"first_wave": sum(ttft[k] > limits["p99"] for k in first_wave),
                                      "refill": sum(ttft[k] > limits["p99"] for k in ttft.keys() - first_wave)},
        "top_5": [{"ttft_s": ttft[k], "first_wave": k in first_wave}
                  for k in sorted(ttft, key=ttft.get, reverse=True)[:5]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "identity", "formal_reader", "timeline_reader", "joint_targets"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
