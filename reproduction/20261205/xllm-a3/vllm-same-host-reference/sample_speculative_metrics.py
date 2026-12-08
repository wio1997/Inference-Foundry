"""Read cumulative vLLM draft counters while the existing benchmark runs."""

import argparse
import collections
import json
from pathlib import Path
import re
import time
from urllib.request import ProxyHandler, build_opener


METRICS = {
    "vllm:spec_decode_num_drafts_total": "draft_rounds",
    "vllm:spec_decode_num_draft_tokens_total": "proposed_tokens",
    "vllm:spec_decode_num_accepted_tokens_total": "accepted_tokens",
}
PATTERN = re.compile(r"^(vllm:spec_decode_num_[a-z_]+_total)(?:\{[^}]*\})?\s+(\S+)")


def parse_metrics(payload):
    values = collections.Counter()
    series = collections.Counter()
    for line in payload.splitlines():
        match = PATTERN.match(line)
        if match and match[1] in METRICS:
            key = METRICS[match[1]]
            count = float(match[2])
            if count < 0 or not count.is_integer():
                raise ValueError(f"Unexpected counter value for {key}")
            values[key] += int(count)
            series[key] += 1
    if not all(series[key] for key in METRICS.values()):
        raise ValueError("Draft counters missing from the endpoint")
    return dict(values), dict(series)


def sample(args):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + args.max_seconds
    with args.output.open("x", buffering=1) as out:
        while not args.terminal.exists() and time.monotonic() < deadline:
            started = time.time()
            record = {"started_utc_epoch_s": started}
            try:
                with opener.open(args.url, timeout=3) as response:
                    counters, series = parse_metrics(response.read().decode())
                record.update(counters=counters, series=series)
            except (OSError, ValueError) as error:
                record["observation_error"] = type(error).__name__
            record["finished_utc_epoch_s"] = time.time()
            print(json.dumps(record), file=out)
            time.sleep(args.interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18168/metrics")
    parser.add_argument("--terminal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--max-seconds", type=int, default=7200)
    args = parser.parse_args()
    if args.interval < 1 or args.max_seconds < 1:
        parser.error("The sampling interval and time limit must be positive")
    sample(args)
