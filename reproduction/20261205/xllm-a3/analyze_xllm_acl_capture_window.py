#!/usr/bin/env python3
"""Measure logged target ACLGraph capture intervals for one xLLM phase."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo


CAPTURE = re.compile(
    r"^I(?P<stamp>\d{8} \S+) +\d+ acl_graph\.py:\d+\] "
    r"Python ACL graph (?P<kind>capture start|captured): model=DeepseekV41Model "
    r"bucket=(?P<bucket>\d+)\b"
)
REPLAY = re.compile(
    r"^I(?P<stamp>\d{8} \S+) +\d+ decode_acl_graph\.py:\d+\] "
    r"Python ACL graph first replay: model=DeepseekV41Model "
    r"bucket=(?P<bucket>\d+) rows=(?P<rows>\d+)\b"
)


def analyze(root, validation, boundaries, timezone):
    proof = json.loads(validation.read_bytes())
    request, timing = (proof[key] for key in ("request", "timing"))
    before, after = [json.loads(line) for line in boundaries.read_text().splitlines()]
    assert before["stage"] == "before_CLI" and after["stage"] == "after_CLI"
    assert (request["phase"], request["input_tokens"]) == (before["phase"], before["input_tokens"])
    assert (request["phase"], request["input_tokens"]) == (after["phase"], after["input_tokens"])
    begin, end = (record["wall_epoch_seconds"] for record in (before, after))

    intervals = []
    by_rank = defaultdict(list)
    first_replay = {}
    event_digest = hashlib.sha256()
    for rank in range(16):
        pending = {}
        path = root / f"rank-{rank}.log"
        for line in path.read_text(errors="replace").splitlines():
            capture = CAPTURE.match(line)
            replay = REPLAY.match(line) if capture is None else None
            event = capture or replay
            if event is None:
                continue
            at = datetime.strptime(event["stamp"], "%Y%m%d %H:%M:%S.%f").replace(tzinfo=timezone).timestamp()
            if not begin <= at <= end:
                continue
            event_digest.update(f"{rank}:{line}\n".encode())
            bucket = int(event["bucket"])
            if replay is not None:
                first_replay.setdefault(rank, (at, bucket, int(replay["rows"])))
            elif capture["kind"] == "capture start":
                assert bucket not in pending, (rank, bucket)
                pending[bucket] = at
            else:
                start = pending.pop(bucket)
                assert timing["SQLite_first_request_wall"] <= start <= at <= timing["SQLite_last_request_wall"]
                intervals.append((start, at))
                by_rank[rank].append((bucket, at - start))
        assert not pending, rank

    assert len(by_rank) == len(first_replay) == 16
    union = []
    for start, end in sorted(intervals):
        if union and start <= union[-1][1]:
            union[-1][1] = max(end, union[-1][1])
        else:
            union.append([start, end])

    durations = [sum(elapsed for _, elapsed in records) for records in by_rank.values()]
    replay_shapes = Counter((bucket, rows) for _, bucket, rows in first_replay.values())
    client_duration = timing["duration_s"]
    union_s = sum(end - start for start, end in union)
    return {
        "scope": "Timestamped target graph log intervals on one host; this is neither device profiling nor Triton compilation time.",
        "input_tokens": request["input_tokens"],
        "client_duration_s": client_duration,
        "phase_validation_sha256": hashlib.sha256(validation.read_bytes()).hexdigest(),
        "rank_and_windowed_graph_event_sha256": event_digest.hexdigest(),
        "ranks": len(by_rank),
        "paired_capture_intervals": len(intervals),
        "per_rank_capture_seconds_range": [min(durations), max(durations)],
        "capture_interval_union_s": union_s,
        "capture_fraction_of_client_wall": union_s / client_duration,
        "capture_windows": [{"offset_from_cli_s": start - begin, "duration_s": end - start} for start, end in union],
        "captured_buckets": sorted({bucket for records in by_rank.values() for bucket, _ in records}),
        "first_target_replay_offset_s_range": [
            min(at for at, _, _ in first_replay.values()) - begin,
            max(at for at, _, _ in first_replay.values()) - begin,
        ],
        "first_target_replay_shapes": [
            {"bucket": bucket, "actual_rows": rows, "ranks": count}
            for (bucket, rows), count in sorted(replay_shapes.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rank_log_dir", "validation", "boundaries"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--server-timezone", default="Asia/Shanghai")
    args = parser.parse_args()
    print(json.dumps(analyze(args.rank_log_dir, args.validation, args.boundaries, ZoneInfo(args.server_timezone)), indent=2))


if __name__ == "__main__":
    main()
