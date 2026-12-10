"""Compare client cohorts and sampled scheduler work for qualified pairs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import mean, median, quantiles


LEADER = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?:\.\d+)? DP(\d+) TP(\d+) EP\d+ PID\d+\] (.*)$")
PREFILL = re.compile(r"^Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
DECODE = re.compile(r"^Decode batch, #running-req: (\d+), .*?accept len: ([\d.]+), accept rate: ([\d.]+), npu graph: (True|False)")


def request_stats(keys, control, candidate, old_text, new_text):
    def elapsed(row):
        return ((row[1] - row[0]) * 1000, (row[-1] - row[1]) * 1000 / 1023)

    def p99(values):
        return values[0] if len(values) == 1 else quantiles(values, n=100, method="inclusive")[98]
    before = [elapsed(control[k]) for k in keys]
    after = [elapsed(candidate[k]) for k in keys]
    values = {}
    for index, metric in enumerate(("ttft_ms", "tpot_ms")):
        original, selected = [[v[index] for v in arm] for arm in (before, after)]
        values[metric] = {"mean_control": mean(original), "mean_candidate": mean(selected),
                          "p99_control": p99(original), "p99_candidate": p99(selected),
                          "median_paired_delta": median(y - x for x, y in zip(original, selected))}
    return {"requests": len(keys), "identical_free_generation": sum(old_text[k] == new_text[k] for k in keys), **values}


def scheduler(stage, accepted, profile):
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    boundary, = (row["SQLite_timestamp_contract"] for row in json.loads(accepted.read_bytes())["phase_checks"]
                 if row["phase"] == "formal" and row["input_tokens"] == profile)
    first, last = boundary["SQLite_first_request_wall"], boundary["SQLite_last_request_wall"]
    prefill, decode = [], []
    for line in log.decode(errors="replace").splitlines():
        match = LEADER.match(line)
        if match is None:
            continue
        stamp, dp, rank, message = match.groups()
        if int(rank) != 4 * int(dp):
            continue
        pre, dec = PREFILL.match(message), DECODE.match(message)
        if pre is None and dec is None:
            continue
        begin = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp()
        if not first <= begin or begin + 1 > last:
            continue
        if pre:
            prefill.append(tuple(map(int, pre.groups())))
        else:
            running, length, rate, graph = dec.groups()
            decode.append((int(running), float(length), float(rate), graph == "True"))
    return {"log_sha256": sha256(log).hexdigest(), "prefill_batches": len(prefill),
            "prefill_new_tokens": sum(row[1] for row in prefill), "prefill_cached_tokens": sum(row[2] for row in prefill),
            "decode_periodic_samples": len(decode), "decode_graph_samples": sum(row[3] for row in decode),
            "decode_batch_sizes": dict(Counter(row[0] for row in decode)),
            "median_periodic_accept_len": median(row[1] for row in decode) if decode else None,
            "median_periodic_accept_rate": median(row[2] for row in decode) if decode else None}


def compare(control, candidate, profile, pair_path, formal, load_times):
    pair = json.loads(pair_path.read_bytes())
    a, b = (next((stage / "runtime/results/sglang").glob("*/accepted_phases.json")) for stage in (control, candidate))
    old_text, new_text = {}, {}
    old, old_sha = formal(a, load_times, profile, predictions=old_text)
    new, new_sha = formal(b, load_times, profile, predictions=new_text)
    if "dynamic_batch_tokenizer" in pair:
        expected = tuple(pair[key]["accepted_phases_sha256"] for key in ("baseline", "dynamic_batch_tokenizer"))
    else:
        expected = (pair["control_accepted_sha256"], pair["candidate_accepted_sha256"])
    assert (old_sha, new_sha) == expected
    assert old.keys() == new.keys() and len(old) == 32
    initial = [set(sorted(d, key=lambda k: d[k][0])[:16]) for d in (old, new)]
    shared = initial[0] & initial[1]
    refill = set(old) - (initial[0] | initial[1])
    return {"input_tokens": profile, "pair_sha256": sha256(pair_path.read_bytes()).hexdigest(),
            "scope": "Paired raw client intervals and sampled scheduler logs from full seconds inside the formal windows. Free generation equality is independent of fixed-answer checks. Periodic acceptance is not token weighted.",
            "first_wave": request_stats(sorted(shared), old, new, old_text, new_text) if shared else None,
            "refill": request_stats(sorted(refill), old, new, old_text, new_text) if refill else None,
            "matched_initial_16": len(shared), "all": request_stats(sorted(old), old, new, old_text, new_text),
            "scheduler": {"control": scheduler(control, a, profile), "candidate": scheduler(candidate, b, profile)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("control", "candidate", "pair", "formal_reader", "timeline_reader"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--profile", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.control, args.candidate, args.profile, args.pair,
                             run_path(str(args.formal_reader))["formal"],
                             run_path(str(args.timeline_reader))["load_times"]), indent=2))
