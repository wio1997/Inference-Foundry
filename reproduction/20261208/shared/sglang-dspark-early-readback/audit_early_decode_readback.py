"""Validate the frozen workload and real per-rank early or shadow readback markers."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(job):
    assert (job / "readback.exit").read_text().strip() == "0"
    stage = Path((job / "candidate.path").read_text().strip())
    proof = json.loads((job / "source-binding.json").read_bytes())
    mode = proof["mode"]
    assert mode in ("native", "shadow", "early") and proof["serving_arguments_unchanged"]
    assert digest(stage / "launch.sh") == proof["candidate_launch_sha256"]
    assert digest(stage / "fixed-answer-65536.json") == QUALITY
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    phases = json.loads(accepted.read_bytes())["phase_checks"]
    for kind, count in (("warmup", 16), ("formal", 32)):
        phase, = (v for v in phases if v["phase"] == kind)
        assert (phase["input_tokens"], phase["output_tokens"], phase["successful"], phase["max_concurrency"]) == (65536, 1024, count, 16)
        assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    token = f"TASK18_{mode.upper()}_DECODE_READBACK ".encode()
    marker = re.compile(token + rb"tp=(\d+) step=(\d+) epoch_ns=(\d+)")
    coverage = Counter()
    steps = set()
    for raw_tp, raw_step, raw_epoch in marker.findall(log):
        tp, step, epoch = int(raw_tp), int(raw_step), int(raw_epoch) / 1e9
        if first <= epoch <= last:
            assert (tp, step) not in steps
            coverage[tp] += 1
            steps.add((tp, step))
    if mode == "native":
        assert b"TASK18_EARLY_DECODE_READBACK " not in log and b"TASK18_SHADOW_DECODE_READBACK " not in log
    else:
        assert set(coverage) == set(range(16)), "The readback path did not cover all 16 ranks within the scoring window"
    report = {"mode": mode, "load_source_sha256": digest(job / "source-binding.json"),
              "accepted_phases_sha256": digest(accepted), "fixed_answer_sha256": QUALITY,
              "server_log_sha256": sha256(log).hexdigest(), "formal_sampled_markers_by_rank": dict(coverage),
              "formal_scoring_eligible": False}
    if mode == "shadow":
        readiness = re.compile(rb"TASK18_SHADOW_READINESS tp=(\d+) prior=(\d+) early=([01]) native=([01]) epoch_ns=(\d+)")
        state = Counter()
        for _, _, early, native, epoch in readiness.findall(log):
            if first <= int(epoch) / 1e9 <= last:
                state[f"early_{early.decode()}_native_{native.decode()}"] += 1
        assert state, "No following Extend sampled the two events"
        report["readiness_before_extend"] = dict(state)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(audit(parser.parse_args().job), indent=2, allow_nan=False))
