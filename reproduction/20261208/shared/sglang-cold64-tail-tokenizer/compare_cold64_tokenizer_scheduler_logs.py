"""Compare recorded scheduler populations and DSpark samples in the formal windows."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


LEADER = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?:\.\d+)? "
                    r"DP(\d+) TP(\d+) EP\d+ PID\d+\] (.*)$")
PREFILL = re.compile(r"^Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
DECODE = re.compile(r"^Decode batch, #running-req: (\d+), .*?accept len: ([\d.]+), "
                    r"accept rate: ([\d.]+), npu graph: (True|False)")


def analyze(stage, expected_sha):
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    raw = accepted.read_bytes()
    assert sha256(raw).hexdigest() == expected_sha
    phase, = (v for v in json.loads(raw)["phase_checks"] if v["phase"] == "formal")
    assert phase["input_tokens"] == 65536 and phase["successful"] == 32
    time = phase["SQLite_timestamp_contract"]
    assert time["SQLite_contained_by_CLI_wall"]
    first, last = time["SQLite_first_request_wall"], time["SQLite_last_request_wall"]
    per_dp = {dp: {"prefill": [], "decode": []} for dp in range(4)}
    ignored_boundary_lines = 0
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    for line in log.decode(errors="replace").splitlines():
        leader = LEADER.match(line)
        if leader is None:
            continue
        stamp, dp_str, rank, message = leader.groups()
        dp = int(dp_str)
        if int(rank) != 4 * dp:
            continue
        prefill, decode = PREFILL.match(message), DECODE.match(message)
        if prefill is None and decode is None:
            continue
        begin = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp()
        if begin < first or begin + 1 > last:
            ignored_boundary_lines += first < begin + 1 and begin < last
            continue
        if prefill:
            per_dp[dp]["prefill"].append(tuple(map(int, prefill.groups())))
        elif decode:
            running, length, rate, graph = decode.groups()
            per_dp[dp]["decode"].append((int(running), float(length), float(rate), graph == "True"))

    def summarize(received):
        prefill, decode = received["prefill"], received["decode"]
        assert prefill and decode
        return {
            "prefill_batches": len(prefill),
            "prefill_new_tokens": sum(tokens for _, tokens, _ in prefill),
            "prefill_cached_tokens": sum(tokens for _, _, tokens in prefill),
            "prefill_new_token_shapes": dict(Counter(tokens for _, tokens, _ in prefill)),
            "decode_periodic_samples": len(decode),
            "decode_running_request_sample_histogram": dict(Counter(n for n, _, _, _ in decode)),
            "decode_logged_accept_len_median": median(n for _, n, _, _ in decode),
            "decode_logged_accept_rate_median": median(n for _, _, n, _ in decode),
            "decode_graph_periodic_samples": sum(graph for _, _, _, graph in decode),
        }

    return {
        "accepted_sha256": expected_sha, "server_log_sha256": sha256(log).hexdigest(),
        "boundary_log_samples_excluded": ignored_boundary_lines,
        "per_dp": {dp: summarize(received) for dp, received in per_dp.items()},
        "all": summarize({k: [row for d in per_dp.values() for row in d[k]]
                          for k in ("prefill", "decode")}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "paired"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pair = json.loads(args.paired.read_bytes())
    a = analyze(args.control, pair["baseline"]["accepted_phases_sha256"])
    b = analyze(args.candidate, pair["dynamic_batch_tokenizer"]["accepted_phases_sha256"])
    print(json.dumps({
        "scope": "One TP leader per DP group. Count only whole logged seconds inside "
                 "the SQLite window. Decode acceptance and populations are periodic "
                 "scheduler samples, not token-weighted totals or collective runtimes.",
        "paired_sha256": sha256(args.paired.read_bytes()).hexdigest(),
        "control": a, "candidate": b,
    }, indent=2))


if __name__ == "__main__":
    main()
