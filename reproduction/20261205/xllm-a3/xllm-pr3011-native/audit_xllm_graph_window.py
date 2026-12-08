"""Correlate logged ACL graph events with the accepted xLLM client windows."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


EVENT = re.compile(
    r"^[IWEF](\d{8} \d\d:\d\d:\d\d\.\d+) \d+ \S+:\d+\] "
    r"Python (?P<context>context KV )?ACL graph "
    r"(?P<event>capture start|captured|first replay):"
)
PHASES = ("warmup", "formal")


def read_windows(run, length):
    windows = {}
    for label, count in zip(PHASES, (16, 32)):
        file = run / "aisbench" / f"{label}_{length}_validated.json"
        raw = file.read_bytes()
        record = json.loads(raw)
        request, timing = record["request"], record["timing"]
        if (
            (request["phase"], request["input_tokens"], request["successful"], request["output_tokens"])
            != (label, length, count, 1024)
            or not timing["SQLite_contained_by_CLI_wall"]
            or not record["steady_activity_passed"]
        ):
            raise ValueError(f"Unexpected accepted client window in {file.name}")
        start, stop = timing["SQLite_first_request_wall"], timing["SQLite_last_request_wall"]
        if not start < stop:
            raise ValueError(f"Invalid endpoints in {file.name}")
        windows[label] = {"start": start, "stop": stop, "receipt_sha256": sha256(raw).hexdigest()}
    return windows


def scan_log(path, windows, log_tz):
    counts = {label: Counter() for label in (*windows, "outside")}
    source = sha256()
    with path.open("rb") as stream:
        for raw in stream:
            source.update(raw)
            match = EVENT.match(raw.decode(errors="replace"))
            if match is None:
                continue
            stamp = datetime.strptime(match[1], "%Y%m%d %H:%M:%S.%f").replace(tzinfo=log_tz)
            timestamp = stamp.timestamp()
            label = next((k for k, v in windows.items() if v["start"] <= timestamp <= v["stop"]), "outside")
            event = match["event"].replace(" ", "_")
            if match["context"]:
                event = f"context_kv_{event}"
            counts[label][event] += 1
    return {"sha256": source.hexdigest(), "events": {k: dict(sorted(v.items())) for k, v in counts.items()}}


def audit(run, length, log_utc_offset_minutes):
    log_tz = timezone(timedelta(minutes=log_utc_offset_minutes))
    windows = read_windows(run, length)
    logs = {f"rank-{rank}": scan_log(run / f"rank-{rank}.log", windows, log_tz) for rank in range(16)}
    totals = {}
    for label in (*PHASES, "outside"):
        counts = Counter()
        for current in logs.values():
            counts.update(current["events"][label])
        totals[label] = dict(sorted(counts.items()))
    return {
        "profile_input_tokens": length,
        "log_utc_offset_minutes": log_utc_offset_minutes,
        "windows": windows,
        "ranks": logs,
        "matching_logged_events": totals,
        "boundary": "This counts explicit events in the retained worker logs. It does not instrument steady replays, eager selections, or device waiting.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--input-tokens", type=int, required=True)
    parser.add_argument("--log-utc-offset-minutes", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.input_tokens, args.log_utc_offset_minutes), indent=2))
