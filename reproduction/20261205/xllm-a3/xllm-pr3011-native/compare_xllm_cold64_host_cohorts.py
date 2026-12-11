"""Fingerprint validated cold-64K requests and compare their client timing across hosts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from audit_sglang_cold64_compact_tail import client_intervals


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def export(run, receipt):
    source = receipt.read_bytes()
    report = json.loads(source)
    assert report["engine"] == "xllm"
    phase, = (row for row in report["phases"] if row["phase"] == "formal" and row["input_tokens"] == 65536)
    assert (phase["valid_requests"], phase["peak_client_concurrency"], phase["output_tokens_per_request"]) == (32, 16, 1024)
    assert not phase["steady_activity"]["observed_activity"]
    name, = (name for name in phase["source_sha256"] if name.endswith("_details.jsonl"))
    raw = (run / "aisbench" / name).read_bytes()
    assert sha256(raw).hexdigest() == phase["source_sha256"][name]
    details = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(details) == len(phase["timestamps_s"]) == 32
    records = []
    for request, timing in zip(details, phase["timestamps_s"]):
        assert request["success"] and request["input_tokens"] == 65536 and request["output_tokens"] == 1024
        records.append({"input_sha256": fingerprint(request["input"]),
                        "output_sha256": fingerprint(request["prediction"]), **timing})
    assert len({row["input_sha256"] for row in records}) == 32
    return {"receipt_sha256": sha256(source).hexdigest(), "records": records}


def compare(spare, primary, same_host=False):
    before, after = ("control", "candidate") if same_host else ("spare", "primary")
    scope = ("Matched freeze and hardware for an xLLM batch-cap change."
             if same_host else "Same recipe and frozen prompts on two hosts.")
    source = {before: json.loads(spare.read_bytes()), after: json.loads(primary.read_bytes())}
    maps = {name: {row["input_sha256"]: row for row in receipt["records"]} for name, receipt in source.items()}
    a, b = maps.values()
    assert a.keys() == b.keys() and len(a) == 32
    statistics, cohorts = {}, {}
    for name, records in maps.items():
        stream = {key: (row["start"], row["first_token"], row["end"]) for key, row in records.items()}
        order = sorted(stream, key=lambda key: stream[key][0])
        origins = stream[order[0]][0]
        cutoff = stream[order[16]][0]
        cohorts[name] = set(order[:16])

        def summarize(keys):
            delays = [stream[key][1] - stream[key][0] for key in keys]
            spans = [stream[key][2] - stream[key][1] for key in keys]
            return {"ttft_median_s": median(delays), "ttft_max_s": max(delays),
                    "post_first_median_s": median(spans), "post_first_max_s": max(spans)}

        statistics[name] = {"receipt_sha256": source[name]["receipt_sha256"],
                            "first_refill_s": cutoff - origins,
                            "client_intervals_s": client_intervals(stream, cutoff),
                            "initial_16": summarize(order[:16]), "refill_16": summarize(order[16:])}
    largest = sorted(a, key=lambda key: (b[key]["first_token"] - b[key]["start"])
                     - (a[key]["first_token"] - a[key]["start"]), reverse=True)[:3]
    return {"scope": scope + " Time before the first token includes queueing and Prefill.",
            "matched_frozen_prompts": len(a), "matched_initial_wave": len(cohorts[before] & cohorts[after]),
            "identical_rendered_outputs": sum(a[key]["output_sha256"] == b[key]["output_sha256"] for key in a),
            "arms": statistics,
            f"largest_{after}_ttft_increases": [{"input_sha256": key,
                                                   f"{before}_ttft_s": a[key]["first_token"] - a[key]["start"],
                                                   f"{after}_ttft_s": b[key]["first_token"] - b[key]["start"],
                                                   f"{before}_initial": key in cohorts[before],
                                                   f"{after}_initial": key in cohorts[after]} for key in largest]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    arm = sub.add_parser("export")
    arm.add_argument("run", type=Path)
    arm.add_argument("receipt", type=Path)
    pair = sub.add_parser("compare")
    pair.add_argument("spare", type=Path)
    pair.add_argument("primary", type=Path)
    pair.add_argument("--same-host", action="store_true")
    args = parser.parse_args()
    result = export(args.run, args.receipt) if args.action == "export" else compare(args.spare, args.primary, args.same_host)
    print(json.dumps(result, indent=2, allow_nan=False))
