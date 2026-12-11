"""Replay observed refill Prefill slots with bounded cross-DP coalescing."""

import argparse
from collections import Counter, deque
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from audit_cold64_extend_handoff import LEADERS, native_steps


SOURCE = "2526ac0802790cdafb4b3307126ff4368cfbd4f516240d13ce8ffd8a1fb817e3"


def replay(slots, hold, minimum_ready):
    pending = {dp: deque() for dp in LEADERS}
    scheduled, delayed, removed = Counter(), Counter(), 0
    for tick in range(min(slots), max(slots) + hold + 1):
        for dp in slots.get(tick, ()):
            pending[dp].append(tick)
        ready = [queue for queue in pending.values() if queue]
        due = any(tick - queue[0] >= hold for queue in ready)
        if ready and (due or len(ready) >= minimum_ready):
            scheduled[len(ready)] += 1
            delayed.update(tick - queue.popleft() for queue in ready)
        elif ready:
            removed += 1
    assert not any(pending.values())
    assert max(delayed) <= hold and sum(delayed.values()) == sum(map(len, slots.values()))
    return {
        "rounds": sum(scheduled.values()),
        "saved_rounds": len(slots) - sum(scheduled.values()),
        "rounds_by_active_dp_count": dict(sorted(scheduled.items())),
        "dispatch_delay_ticks": dict(sorted(delayed.items())),
        "ticks_holding_ready_work": removed,
    }


def audit(job, tools):
    evidence = (job / "analysis/extend-handoff.json").read_bytes()
    assert sha256(evidence).hexdigest() == SOURCE
    expected = json.loads(evidence)
    stage = Path((job / "candidate.path").read_text().strip())
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    raw = accepted.read_bytes()
    assert sha256(raw).hexdigest() == expected["accepted_phases_sha256"]
    phase, = (row for row in json.loads(raw)["phase_checks"] if row["phase"] == "formal")
    clock = phase["SQLite_timestamp_contract"]
    anchor = json.loads((accepted.parent / "clock_anchor.json").read_bytes())
    offset = anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    assert sha256(log).hexdigest() == expected["server_log_sha256"]
    groups, incomplete = native_steps(log, clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"], offset)
    assert not incomplete and len(groups) == expected["all"]["complete_steps"]

    formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    streams, _ = formal(accepted, load_times, 65536)
    cut = sorted(row[0] for row in streams.values())[16]

    slots = {}
    for group in groups:
        if max(row["retire_end_ns"] for row in group.values()) / 1e9 < cut:
            continue
        active = tuple(dp for dp, row in group.items() if row["mode"] == "EXTEND" and row["tokens"] == 8192)
        assert active and sum(row["tokens"] for row in group.values()) == len(active) * 8192
        step = group[0]["step"]
        assert step not in slots
        slots[step] = active
    assert len(slots) == expected["after_first_refill"]["complete_steps"]
    per_dp = Counter(dp for active in slots.values() for dp in active)
    return {
        "scope": "Frozen observed local Prefill releases from sampled global Extend steps, with FIFO per DP. Retimed dispatch ignores changes to Decode, arrivals and later readiness. Round counts are scenario outputs.",
        "source_sha256": SOURCE,
        "observed_rounds": len(slots),
        "observed_chunks_by_dp": dict(sorted(per_dp.items())),
        "rounds_floor_without_release_constraints": max(per_dp.values()),
        "scenarios": [{"hold_native_ticks": hold, "minimum_ready_dps": count, **replay(slots, hold, count)}
                      for hold in (0, 3, 6, 12) for count in (2, 3, 4)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("tools", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
