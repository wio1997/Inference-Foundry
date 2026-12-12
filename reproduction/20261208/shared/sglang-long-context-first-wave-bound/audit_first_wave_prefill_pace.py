"""Reconstruct first-wave prefill report intervals in the selected long runs."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import re
from statistics import median

from collect_first_wave_routing import collect


LOG_PINS = {
    131072: "f9fe4ca691378114da3683898e386c26e4003078de78281fe6262d4eba764c8c",
    262144: "624391bb391239f86edf04ba2dbf4366d54b489db5bd25cbe7af29fc80d4773f",
}
REPORTER_SHA = "c50bf1947202c540e13bc5051ece541c2c619ed8ab3d2435677b414b33cb2a49"
REPORT = re.compile(
    rb"^\[([-0-9 :]+) DP(\d+) TP\d+ EP\d+ PID\d+\] Prefill batch(?: \[\d+\])?, (.*)", re.M
)
FIELDS = {
    "new": rb"#new-token: (\d+)",
    "cached": rb"#cached-token: (\d+)",
    "running": rb"#running-req: (\d+)",
    "replay": rb"#replay-token: (\d+)",
    "rate": rb"input throughput \(token/s\): (\d+\.\d+)",
}


def analyze(stage, *, expected_routing=None, expected_log=None):
    routing = collect(stage, expected=expected_routing)
    length = routing["input_tokens"]
    before = routing["first_request_wall_s"]
    cutoff = before + routing["next_route_offset_s"]
    raw = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    signature = sha256(raw).hexdigest()
    assert signature == (LOG_PINS[length] if expected_log is None else expected_log)
    by_dp = defaultdict(list)
    for stamp, dp, payload in REPORT.findall(raw):
        wall = datetime.fromisoformat(stamp.decode()).replace(tzinfo=timezone.utc).timestamp()
        if int(before) <= wall <= int(cutoff):
            fields = {key: re.search(pattern, payload) for key, pattern in FIELDS.items()}
            values = {key: float(match[1]) if match else 0 for key, match in fields.items()}
            assert all(fields[key] for key in ("new", "cached", "running", "rate"))
            by_dp[int(dp)].append((wall, values))
    chunks = length // 8192
    assert set(by_dp) == set(range(4))
    results = {}
    for dp, samples in sorted(by_dp.items()):
        assert 4 * chunks <= len(samples) <= 4 * chunks + 1
        first_wave = samples[:4 * chunks]
        # Require the last retained report's entire one-second bucket to
        # precede the first refill route. Ignore a possible extra report there.
        assert first_wave[-1][0] + 1 <= cutoff
        assert all(v["new"] == 8192 and v["cached"] == 0 and v["rate"] > 0.005 for _, v in first_wave)
        intervals = []
        for batch in range(4):
            block = [v for _, v in first_wave[batch * chunks:(batch + 1) * chunks]]
            assert all(v["running"] == batch for v in block)
            # A block's first rate depends on the preceding report, so keep
            # those boundaries out of the matched within-block comparison.
            intervals.append([(v["new"] + v["replay"]) / v["rate"] for v in block[1:]])
        sums = [sum(block) for block in intervals]
        saving = [value - sums[0] for value in sums[1:]]
        results[dp] = {
            "blocks_by_running_requests": [{"running_requests_reported": i, "report_count": chunks,
                                            "interior_interval_sum_s": sums[i], "interior_interval_median_s": median(block)}
                                           for i, block in enumerate(intervals)],
            "model_later_blocks_cumulative_advance_s": list(accumulate(saving)),
        }
    return {
        "input_tokens": length, "source_server_log_sha256": signature, "accepted_sha256": routing["accepted_sha256"],
        "reported_prefill_chunk_tokens": 8192, "per_dp": results,
        "model_largest_first_token_advance_s": max(max(x["model_later_blocks_cumulative_advance_s"]) for x in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reporter", type=Path)
    parser.add_argument("stages", type=Path, nargs=2)
    args = parser.parse_args()
    assert sha256(args.reporter.read_bytes()).hexdigest() == REPORTER_SHA
    print(json.dumps({
        "scope": "Prefill reporter intervals include host pacing and concurrent work. The counterfactual sets each later block's interior intervals to those of its first local block and holds the request-boundary intervals fixed. These are not kernel-only times or a prediction of a new schedule.",
        "reporter_sha256": REPORTER_SHA,
        "profiles": [analyze(stage) for stage in args.stages],
    }, indent=2))
