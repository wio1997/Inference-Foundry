"""Join a DeepInfer formal receipt to complete periodic CPU and device windows."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


LEADERS = (0, 4, 8, 12)
LOG = re.compile(
    r"\[INFO (\d\d-\d\d \d\d:\d\d:\d\d) stats_logger\.py:\d+\] "
    r"RANK (\d+), GPU \d+, step (\d+), \[(cpu|cuda|stats)\] \((.*)\)"
)
COUNTERS = re.compile(r"(?:^| \| )([\w.:-]+) cur[\d.]+ms/mean([\d.]+)ms/max[\d.]+ms/(\d+)calls")
KEEP = {
    "engine_step:prefill", "engine_step:decode", "schedule", "schedule:cpp", "run_workers",
    "worker.post_process.sync", "device_forward", "device_sample", "mlp", "attn-layer-18",
    "prefill_core_attn",
}
STATS = re.compile(r"(?:^| \| )(prompt_TPS|verified_tokens|accepted_tokens|avg_verified_len|running) ([\d.]+)")


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def extract(root):
    receipt, receipt_sha = load(root / "aisbench/formal_65536_validated.json")
    request = receipt["request"]
    workload = [request[k] for k in ("input_tokens", "successful", "output_tokens", "max_concurrency")]
    if workload != [65536, 32, 1024, 16] or not receipt["steady_activity_passed"]:
        raise ValueError("Expected a qualified cold-64K formal receipt")
    if not request["exact_actual_inputs_match_shared_dataset"]:
        raise ValueError("Expected the frozen input workload")
    start, end = (receipt["timing"][k] for k in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    year = datetime.fromtimestamp(start, timezone.utc).year
    rows = {}
    digest = sha256()
    with (root / "engine.log").open("rb") as source:
        for line in source:
            digest.update(line)
            match = LOG.search(line.decode(errors="replace"))
            if not match:
                continue
            stamp, rank, step, kind, payload = match.groups()
            rank, step = int(rank), int(step)
            if rank not in LEADERS:
                continue
            moment = datetime.strptime(f"{year}-{stamp}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            offset = moment.timestamp() - start
            if not -90 <= offset <= end - start + 15:
                continue
            by_rank = rows.setdefault(step, {}).setdefault(rank, {})
            if kind in by_rank:
                raise ValueError(f"Duplicate {kind} sample at {step} on rank {rank}")
            fields = (dict((name, float(value)) for name, value in STATS.findall(payload)) if kind == "stats"
                      else {name: [float(mean), int(count)] for name, mean, count in COUNTERS.findall(payload)
                            if name in KEEP})
            by_rank[kind] = {"offset_s": offset, "values": fields}
    return {"scope": "Anonymized timing counters from four DP leaders on a single 910C node.",
            "formal_receipt_sha256": receipt_sha, "formal_details_sha256": receipt["detail_sha256"],
            "engine_log_sha256": digest.hexdigest(), "client_wall_s": end - start, "steps": rows}


def client_phase(receipt, expected_sha, observed_sha):
    if observed_sha != expected_sha:
        raise ValueError("The independent SQLite receipt disagrees with phase comparison provenance")
    row, = (row for row in receipt["phases"] if row["phase"] == "formal" and row["input_tokens"] == 65536)
    if ((row["valid_requests"], row["output_tokens_per_request"], row["peak_client_concurrency"]) != (32, 1024, 16)
            or row["steady_activity"]["observed_activity"]):
        raise ValueError("Expected a qualified formal SQLite window")
    req = sorted((x["start"], x["first_token"], x["end"]) for x in row["timestamps_s"])
    if len(req) != 32 or not all(a <= b <= c for a, b, c in req):
        raise ValueError("Expected all 32 request timelines")
    first_start = req[0][0]
    last_end = max(c for _, _, c in req)
    first_tokens = sorted(b - first_start for _, b, _ in req[:16])
    return row, {"first_token_s": first_tokens[0], "first_wave_last_first_token_s": first_tokens[-1],
                 "first_wave_first_tokens_s": first_tokens, "first_refill_s": req[16][0] - first_start,
                 "last_first_token_s": max(b for _, b, _ in req) - first_start,
                 "wall_s": last_end - first_start}


def sample_windows(native, phase):
    steps = {int(step): {int(rank): kinds for rank, kinds in rows.items()} for step, rows in native["steps"].items()}
    intervals = [
        ("first_wave_prefill_or_mixed", 0, phase["first_wave_last_first_token_s"]),
        ("first_wave_decode", phase["first_wave_last_first_token_s"], phase["first_refill_s"]),
        ("refill_mixed", phase["first_refill_s"], phase["last_first_token_s"]),
        ("final_decode", phase["last_first_token_s"], phase["wall_s"]),
    ]
    windows = []
    exclusions = []
    for step, after in sorted(steps.items()):
        before = steps.get(step - 100, {})
        if not all("cpu" in before.get(rank, {}) and {"cpu", "cuda", "stats"} <= after.get(rank, {}).keys()
                   for rank in LEADERS):
            continue
        lower = min(before[rank]["cpu"]["offset_s"] for rank in LEADERS)
        upper = max(after[rank][kind]["offset_s"] for rank in LEADERS for kind in ("cpu", "cuda", "stats"))
        if upper <= 0 or lower >= phase["wall_s"]:
            continue
        matches = [name for name, start, end in intervals if lower >= start + 1 and upper <= end - 1]
        ranks = {rank: {kind: entry["values"] for kind, entry in after[rank].items()} for rank in LEADERS}
        complete = all(r["cpu"].get("schedule", [0, 0])[1] == 100 for r in ranks.values())
        if not matches or not complete:
            exclusions.append({"last_step": step, "log_window_s": [lower, upper],
                               "reason": "phase boundary" if complete else "incomplete scheduler window"})
            continue
        decode_only = all(r["cpu"].get("engine_step:decode", [0, 0])[1] == 100
                          and r["stats"]["prompt_TPS"] == 0 and "prefill_core_attn" not in r["cuda"]
                          for r in ranks.values())
        windows.append({"phase": matches[0], "last_step": step, "log_window_s": [lower, upper],
                        "native_all_leader_decode_only": decode_only, "ranks": ranks})
    return windows, exclusions


def summarize_window(window):
    rows = list(window["ranks"].values())
    result = {"phase": window["phase"], "last_step": window["last_step"], "native_all_leader_decode_only":
              window["native_all_leader_decode_only"]}
    for key, kind in (("engine_step:decode", "cpu"), ("device_forward", "cuda"), ("device_sample", "cuda"),
                      ("schedule", "cpu"), ("worker.post_process.sync", "cpu")):
        values = [row[kind][key][0] for row in rows if key in row[kind]]
        if values:
            result[f"{key}_leader_median_mean_ms"] = median(values)
    verified = sum(row["stats"]["verified_tokens"] for row in rows)
    accepted = sum(row["stats"]["accepted_tokens"] for row in rows)
    result["leader_pooled_draft_verified"] = int(verified)
    result["leader_pooled_draft_accepted"] = int(accepted)
    result["leader_pooled_draft_acceptance_rate"] = accepted / verified if verified else None
    result["leader_running_series_at_sample"] = [int(row["stats"]["running"]) for row in rows]
    return result


def audit(native_path, deepinfer_path, vllm_path, prior_path):
    native, native_sha = load(native_path)
    prior, prior_sha = load(prior_path)
    deepinfer, di_sha = load(deepinfer_path)
    vllm, vl_sha = load(vllm_path)
    row, di = client_phase(deepinfer, prior["deepinfer"]["receipt_sha256"], di_sha)
    _, vl = client_phase(vllm, prior["vllm_034_a3"]["receipt_sha256"], vl_sha)
    if (row["accepted_request_receipt_sha256"] != native["formal_receipt_sha256"]
            or native["formal_details_sha256"] not in row["source_sha256"].values()
            or abs(native["client_wall_s"] - di["wall_s"]) >= 0.001):
        raise ValueError("Native log window and independent client run are different runs")
    windows, exclusions = sample_windows(native, di)
    if not any(w["phase"] == "final_decode" and w["native_all_leader_decode_only"] for w in windows):
        raise ValueError("Formal tail has no complete device-verified Decode sample")
    return {
        "scope": "Complete 100-step windows on four DP leaders, with one second of margin at phase boundaries. "
                 "Timers may overlap; periodic statistics have no request identifier. Only DeepInfer has native "
                 "timer evidence here. Same-host vLLM is a client-phase reference.",
        "source_sha256": {"deepinfer_sqlite": di_sha, "vllm_sqlite": vl_sha, "prior": prior_sha,
                          "anonymized_native": native_sha, "engine_log": native["engine_log_sha256"]},
        "client_boundaries": {"deepinfer": di, "vllm_034_a3": vl},
        "windows": windows, "excluded": exclusions,
        "window_metrics": [summarize_window(w) for w in windows],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    extract_args = modes.add_parser("extract")
    extract_args.add_argument("run", type=Path)
    audit_args = modes.add_parser("audit")
    for name in ("native", "deepinfer", "vllm", "prior"):
        audit_args.add_argument(name, type=Path)
    args = parser.parse_args()
    result = (extract(args.run) if args.mode == "extract" else audit(args.native, args.deepinfer, args.vllm, args.prior))
    print(json.dumps(result, separators=(",", ":") if args.mode == "extract" else None,
                     indent=None if args.mode == "extract" else 2, allow_nan=False))
