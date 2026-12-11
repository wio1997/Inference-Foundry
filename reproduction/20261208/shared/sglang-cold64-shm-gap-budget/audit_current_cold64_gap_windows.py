"""Recompute the admitted 64K gap budget and locate coarse scheduler observations."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path


CURRENT_TARGETS = "e281f484a73e2d38cff85f5fa706fb26a7255a198439843f4519dadb24d694ff"
SCHEDULER_BATCH = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) TP\d+ EP\d+(?: PID\d+)?\] "
    r"(Prefill|Decode) batch, (.*)"
)
NEW_TOKENS = re.compile(r"#new-token: (\d+), #cached-token: (\d+)")


def audit(accepted, targets, previous_budget, replay, formal_reader, timeline_reader, server_log):
    if sha256(targets.read_bytes()).hexdigest() != CURRENT_TARGETS:
        raise ValueError("Use the selected main-host 1.5x targets after admitting xLLM 263.4418 TPS")
    accepted_raw = accepted.read_bytes()
    controller = run_path(str(previous_budget))["summarize"]
    controller.__globals__["TARGETS"] = CURRENT_TARGETS
    result = controller(accepted, targets, run_path(str(replay)), run_path(str(formal_reader))["formal"],
                        run_path(str(timeline_reader))["load_times"])
    phase, = (x for x in json.loads(accepted_raw)["phase_checks"]
              if x["phase"] == "formal" and x["input_tokens"] == 65536)
    timing = phase["SQLite_timestamp_contract"]
    origin = timing["SQLite_first_request_wall"]
    if abs(timing["duration_s"] - result["profile"]["original"]["wall_s"]) > 0.001:
        raise ValueError("Accepted report and SQLite clock disagree")

    highest = result["largest_waiting_contributions"]
    digest = sha256()
    observations = [Counter() for _ in highest]
    with server_log.open("rb") as source:
        for line in source:
            digest.update(line)
            match = SCHEDULER_BATCH.match(line.decode(errors="replace"))
            if not match:
                continue
            stamp, dp, mode, payload = match.groups()
            left = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() - origin
            new_tokens = NEW_TOKENS.search(payload)
            shape = f"{new_tokens[1]} new, {new_tokens[2]} cached" if new_tokens else ""
            for gap, events in zip(highest, observations):
                # A log timestamp identifies only a one-second bin.
                if left < gap["to_seconds"] and left + 1 > gap["from_seconds"]:
                    events[mode, int(dp), shape] += 1
    for gap, events in zip(highest, observations):
        gap["scheduler_messages_in_overlapping_seconds"] = [
            {"kind": mode, "dp": dp, "tokens": shape, "count": count}
            for (mode, dp, shape), count in sorted(events.items())
        ]
    result["source_sha256"] = {"accepted_phases": sha256(accepted_raw).hexdigest(),
                               "details": phase["details_sha256"], "server_log": digest.hexdigest()}
    result["scheduler_log_scope"] = (
        "Second-resolution log messages whose time bins intersect the client gap. These messages identify "
        "candidate scheduler steps around the gap; they do not identify device timing or establish causality."
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "targets", "previous_budget", "replay", "formal_reader", "timeline_reader", "server_log"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
