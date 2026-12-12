"""Compare the ready-copy arm with its selected same-host reference."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path

from audit_early_decode_readback_pair import client_metrics
from audit_tp4_adaptive_pair_timeline import phases
from stage_c256_prefill_two_waves import QUALITY
from stage_c256_two_wave_tokenizer import TWO_WAVE_ACCEPTED


STATS = re.compile(rb"TP(\d+) EP\d+ PID\d+\] TASK18_NPU_(?:READY|SLOT)_SEQ_LEN calls=(\d+) epoch_ns=(\d+) ([^\n]+)")
PROFILES = {
    65536: ("d80042887376d8c7b10baebb5b950cc94be19a38eb4dfd63888564ccb3516af4",
             "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"),
    262144: (TWO_WAVE_ACCEPTED, QUALITY),
}


def counters(log, first, last):
    stages = {}
    initial = {}
    for rank, count, stamp, raw in STATS.findall(log):
        rank, count = int(rank), int(count)
        values = {k: int(v) for k, v in (x.split("=") for x in raw.decode().split())}
        assert sum(values.values()) == count
        t = int(stamp) / 1e9
        if first <= t <= last:
            initial.setdefault(rank, values)
            stages[rank] = values
    differences = {}
    for rank, values in stages.items():
        delta = Counter(values)
        delta.subtract(initial[rank])
        assert min(delta.values()) >= 0
        differences[str(rank)] = dict(delta)
    return {"scope": "Cumulative changes between the first and last logged points within the formal window for each rank. Unlogged boundary calls are excluded.",
            "rank_deltas": differences}


def audit(selected, candidate, tools, candidate_label="ready_copy", input_tokens=262144):
    selected_digest, expected_quality = PROFILES[input_tokens]
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    streams, output = {}, {}
    for label, arm in (("selected", selected), (candidate_label, candidate)):
        assert (arm / "formal.exit").read_text().strip() == "0"
        quality = sha256((arm / f"fixed-answer-{input_tokens}.json").read_bytes()).hexdigest()
        assert quality == expected_quality
        receipt, = (arm / "runtime/results/sglang").glob("*/accepted_phases.json")
        payload = json.loads(receipt.read_bytes())
        for phase_name, count in (("warmup", 16), ("formal", 32)):
            phase, = (r for r in payload["phase_checks"] if r["phase"] == phase_name)
            assert (phase["successful"], phase["input_tokens"], phase["output_tokens"], phase["max_concurrency"]) == (count, input_tokens, 1024, 16)
            assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
        load_times = run_path(str(arm / "runtime/analyze_stream_timeline.py"))["load_times"]
        rows, digest = reader(receipt, load_times, input_tokens)
        if label == "selected":
            assert digest == selected_digest
        clock = phase["SQLite_timestamp_contract"]
        assert clock["SQLite_contained_by_CLI_wall"]
        log = (arm / "runtime/baseline/sglang/server.log").read_bytes()
        observed = counters(log, clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])
        output[label] = {"accepted_sha256": digest, "metrics": client_metrics(rows), "client_phase_seconds": phases(rows),
                         "fixed_answer_sha256": quality, "readback_counters": observed}
        streams[label] = rows
    a, b = streams.values()
    assert a.keys() == b.keys() and len(a) == 32
    assert set(sorted(a, key=lambda key: a[key][0])[:16]) == set(sorted(b, key=lambda key: b[key][0])[:16])
    return {"scope": f"Same-host sequential cold {input_tokens // 1024}K selected reference and opt-in candidate. The candidate may fall back to native.",
            "matched_requests": 32, "matched_initial_wave": 16, **output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selected", "candidate", "tools"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--candidate-label", choices=("ready_copy", "slot_copy"), default="ready_copy")
    parser.add_argument("--input-tokens", type=int, choices=tuple(PROFILES), default=262144)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
