"""Compare a completed same-host DeepInfer 8192/12288-token Prefill pair."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, quantiles


def wall_by_state(timestamps):
    events = sorted((row[key], kind) for row in timestamps
                    for kind, key in enumerate(("start", "first_token", "end")))
    left = events[0][0]
    states = defaultdict(float)
    waiting = streaming = 0
    for right, kind in events:
        state = "mixed" if waiting and streaming else "waiting" if waiting else "streaming_only" if streaming else "idle"
        states[state] += right - left
        left = right
        waiting += (kind == 0) - (kind == 1)
        streaming += (kind == 1) - (kind == 2)
    if waiting or streaming:
        raise ValueError("Unclosed request intervals")
    return dict(states)


def analyze(stage, budget):
    receipt = stage / f"arm-{budget}-sqlite.json"
    raw = receipt.read_bytes()
    j = json.loads(raw)
    if j["engine"] != "deepinfer":
        raise ValueError("Expected a DeepInfer receipt")
    for label, count in (("warmup", 16), ("formal", 32)):
        phase, = (r for r in j["phases"] if r["phase"] == label and r["input_tokens"] == 32768)
        if ((phase["valid_requests"], phase["output_tokens_per_request"], phase["peak_client_concurrency"])
                != (count, 1024, 16) or phase["steady_activity"]["observed_activity"]):
            raise ValueError(f"The {budget}-token arm has an invalid {label} window")
    quality, = j["fixed_answer_quality"]
    if (quality["fixed_answer_exact"], quality["short_positive_controls_exact"]) != (16, 2):
        raise ValueError("The arm did not pass the frozen fixed answers")
    owners = (stage / f"arm-{budget}-ownership.jsonl").read_bytes()
    samples = [json.loads(line) for line in owners.splitlines()]
    if not samples or any((r["task_pids"], r["foreign_processes"]) != (16, 0) for r in samples):
        raise ValueError(f"Unexpected ownership in the {budget}-token arm")
    timestamps = phase["timestamps_s"]
    ttft = [(r["first_token"] - r["start"]) * 1000 for r in timestamps]
    tpot = [(r["end"] - r["first_token"]) * 1000 / 1023 for r in timestamps]
    return {
        "sqlite_sha256": sha256(raw).hexdigest(),
        "ownership_sha256": sha256(owners).hexdigest(),
        "measurement_scope_sha256": j["measurement_scope_sha256"],
        "fixed_answer_sha256": quality["receipt_sha256"],
        "output_tps": phase["output_tokens_per_s"],
        "wall_s": phase["client_duration_s"],
        "wall_by_client_state_s": wall_by_state(timestamps),
        "ttft_ms": {"mean": mean(ttft), "p99": quantiles(ttft, n=100, method="inclusive")[-1]},
        "tpot_ms": {"mean": mean(tpot), "p99": quantiles(tpot, n=100, method="inclusive")[-1]},
    }


def compare(stage):
    if (stage / "pair.exit").read_text().strip() != "0":
        raise ValueError("The budget pair has not completed successfully")
    raw = (stage / "launcher-contrast.json").read_bytes()
    contrast = json.loads(raw)
    if contrast["fixed_any_interval"] != 4 or contrast["only_change"] != ["--max-num-batched-tokens", 8192, 12288]:
        raise ValueError("The expected fixed-ANY4 launch contrast changed")
    control, candidate = (analyze(stage, n) for n in (8192, 12288))
    for key in ("measurement_scope_sha256", "fixed_answer_sha256"):
        if control[key] != candidate[key]:
            raise ValueError(f"The pair differs in {key}")
    return {
        "scope": "Same-host cold 32K C16, 32×1024 formal per arm, fixed ANY4.",
        "launcher_contrast_sha256": sha256(raw).hexdigest(),
        "candidate_first": contrast["order"] == [12288, 8192],
        "control_8192": control,
        "candidate_12288": candidate,
        "throughput_change_pct": 100 * (candidate["output_tps"] / control["output_tps"] - 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.stage), indent=2))
