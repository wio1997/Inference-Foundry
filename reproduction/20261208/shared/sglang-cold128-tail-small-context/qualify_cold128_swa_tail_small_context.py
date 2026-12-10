"""Qualify the actual 128K replay-tail shapes and compare the same-host score."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


PROFILE = 131072
CONTROL = "b6ecccedc7dda2e70628c3e1c647a1dc793c19ab4312241af4c67cc4b71e748c"
QUALITY = "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a"
LATENCY = ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
CONTEXT = re.compile(rb"TASK18_SWATAIL_CONTEXT_READY rank=(\d+) max_rows=(\d+) ccl_buffer_size=(\d+) layers=(\d+)")
ACTIVATION = re.compile(rb"TASK18_SWATAIL_NATIVE_MOE rank=(\d+) layer=(\d+) local_rows=(\d+) dispatch_rows=(\d+) step=(\d+) wall_ns=(\d+)")


def read(stage):
    assert (stage / "formal.exit").read_text().strip() == "0"
    raw_quality = (stage / f"fixed-answer-{PROFILE}.json").read_bytes()
    assert sha256(raw_quality).hexdigest() == QUALITY
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    raw = accepted.read_bytes()
    data = json.loads(raw)
    phase_rows = {row["phase"]: row for row in data["phase_checks"]}
    assert len(data["phase_checks"]) == 2 and set(phase_rows) == {"warmup", "formal"}
    for name, requests in {"warmup": 16, "formal": 32}.items():
        row = phase_rows[name]
        assert (row["input_tokens"], row["successful"], row["max_concurrency"], row["output_tokens"]) == (
            PROFILE, requests, 16, 1024
        )
        assert row["exact_actual_inputs_match_shared_dataset"] and not row["steady_activity"]["observed_activity"]
    first = phase_rows["formal"]
    details = (accepted.parent / first["details"]).read_bytes()
    assert sha256(details).hexdigest() == first["details_sha256"]
    inputs = {sha256(json.loads(line)["input"].encode()).hexdigest() for line in details.splitlines()}
    assert len(inputs) == 32
    metrics, = data["formal_metrics"]
    return sha256(raw).hexdigest(), first["SQLite_timestamp_contract"], inputs, metrics


def qualify(reference, candidate, export):
    old, _, inputs, before = read(reference)
    new, window, new_inputs, after = read(candidate)
    assert old == CONTROL and inputs == new_inputs
    receipt = json.loads(export.read_bytes())
    assert receipt["formal_metrics"] == [after]
    formal, = (r for r in receipt["phases"] if r["phase"] == "formal")
    assert formal["valid_requests"] == 32

    log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
    first, last = window["SQLite_first_request_wall"], window["SQLite_last_request_wall"]
    assert window["SQLite_contained_by_CLI_wall"]
    allocated = [tuple(map(int, match)) for match in CONTEXT.findall(log)]
    assert len(allocated) == 16 and {r for r, _, _, _ in allocated} == set(range(16))
    assert all(rows == 32 and size > 0 and layers == 40 for _, rows, size, layers in allocated)
    assert b"TASK18_SGLANG_MEGA_MOE_READY " not in log
    activated = [tuple(map(int, match)) for match in ACTIVATION.findall(log)]
    observed = [row for row in activated if first <= row[-1] / 1e9 <= last]
    assert {r for r, *_ in observed} == set(range(16))
    assert all(layer == 20 and 0 <= local <= common <= 32
               for _, layer, local, common, _, _ in observed)
    actual = formal["output_tokens_per_s"]
    reference_tps = 238.109263
    baseline_tps = 32768 / before["duration_s"]
    assert abs(baseline_tps - reference_tps) < .002
    return {
        "scope": "Same-host cold 128K one-arm change, independently checked against an accepted control.",
        "control_accepted_sha256": old, "candidate_accepted_sha256": new,
        "fixed_answer_sha256": QUALITY, "candidate_sqlite_sha256": sha256(export.read_bytes()).hexdigest(),
        "control": {"output_tps": baseline_tps, **{k: before[k] for k in LATENCY}},
        "candidate": {"output_tps": actual, **{k: after[k] for k in LATENCY}},
        "formal_activation_samples_by_rank": dict(sorted(Counter(row[0] for row in observed).items())),
        "reported_context_bytes_by_rank": {r: size for r, _, size, _ in sorted(allocated)},
        "observed_local_rows": sorted({row[2] for row in observed}),
        "observed_common_rows": sorted({row[3] for row in observed}),
        "route_mark_log_sha256": sha256(log).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "export"):
        parser.add_argument(name, type=Path)
    print(json.dumps(qualify(**vars(parser.parse_args())), indent=2))
