"""Qualify the same-host cold 256K dispatch pair against raw client clocks."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
import shlex

from audit_tp4_adaptive_pair_timeline import phases
from audit_early_decode_readback_pair import client_metrics
from stage_c256_prefill_two_waves import COLD128_WRAPPER_SHA, WRAPPER, WRAPPER_SHA, render
from stage_fuseep_batch_validation_formal import read_manifest


HITS = re.compile(rb"TASK18_TWO_RECEIVE_WAVES rank=(\d+) sample=(\d+) source_rows=(\d+) epoch_ns=(\d+)")


def scope(control, candidate, wrapper_sha=WRAPPER_SHA):
    launch = []
    for arm in (control, candidate):
        label = (arm / "name").read_text().strip()
        launch.append([x.replace(str(arm), "<ARM>").replace(label, "<NAME>")
                       for x in shlex.split((arm / "launch.sh").read_text())])
    assert launch[0] == launch[1]
    suffix = f":{WRAPPER}:ro"
    wrapper, = (Path(x.removeprefix("<ARM>/")[:-len(suffix)]) for x in launch[0]
                if x.startswith("<ARM>/") and x.endswith(suffix))
    assert (candidate / wrapper).read_text() == render((control / wrapper).read_bytes(), wrapper_sha)
    a, b = [read_manifest(arm / "inputs.sha256") for arm in (control, candidate)]
    changed = {name for name in a.keys() | b.keys() if a.get(name) != b.get(name)}
    assert changed == {"name", "launch.sh", "launch-review.json", wrapper.as_posix()}
    return {"identical_normalized_launch": True, "dispatch_wrapper_only_source_change": wrapper.as_posix()}


def observed_hits(log, window):
    first, last = (window[key] for key in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    samples = defaultdict(dict)
    for rank, sample, rows, epoch in HITS.findall(log):
        if first <= int(epoch) / 1e9 <= last:
            rank, sample = int(rank), int(sample)
            assert rank not in samples[sample]
            samples[sample][rank] = int(rows)
    complete = [rows for rows in samples.values() if rows.keys() == set(range(16))]
    assert complete and any(set(rows.values()) == {2048} for rows in complete)
    return {"formal_sampled_steps_with_all_16_ranks": len(complete),
            "formal_sampled_steps_with_all_16_ranks_at_2048_rows": sum(set(rows.values()) == {2048} for rows in complete)}


def audit(job, tools, input_tokens=262144, wrapper_sha=WRAPPER_SHA):
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    stages, streams, output = {}, {}, {}
    for arm in ("control", "two-wave"):
        stage = Path((job / f"{arm}.path").read_text().strip()).resolve(strict=True)
        stage.relative_to(job)
        assert (stage / "formal.exit").read_text().strip() == "0"
        receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
        raw = json.loads(receipt.read_bytes())
        for kind, count in (("warmup", 16), ("formal", 32)):
            phase, = (p for p in raw["phase_checks"] if p["phase"] == kind)
            assert (phase["input_tokens"], phase["output_tokens"], phase["successful"], phase["max_concurrency"]) == (input_tokens, 1024, count, 16)
            assert not phase["steady_activity"]["observed_activity"] and phase["exact_actual_inputs_match_shared_dataset"]
        clock = phase["SQLite_timestamp_contract"]
        assert clock["SQLite_contained_by_CLI_wall"]
        log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
        hits = observed_hits(log, clock) if arm == "two-wave" else None
        if arm == "control":
            assert not HITS.search(log)
        timeline = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
        rows, accepted_sha = reader(receipt, timeline, input_tokens)
        stats = client_metrics(rows)
        assert abs(clock["duration_s"] - stats["wall_s"]) < .001
        streams[arm], stages[arm] = rows, stage
        output[arm] = {
            "accepted_sha256": accepted_sha, "metrics": stats, "client_phase_seconds": phases(rows),
            "fixed_answer_sha256": sha256((stage / f"fixed-answer-{input_tokens}.json").read_bytes()).hexdigest(), "hits": hits,
        }
    a, b = streams["control"], streams["two-wave"]
    assert a.keys() == b.keys() and len(a) == 32
    assert set(sorted(a, key=lambda key: a[key][0])[:16]) == set(sorted(b, key=lambda key: b[key][0])[:16])
    assert output["control"]["fixed_answer_sha256"] == output["two-wave"]["fixed_answer_sha256"]
    return {"scope": f"Cold {input_tokens // 1024}K, C16, same host, two-wave then control. Both accepted phases had no compile activity.",
            "matched_requests": 32, "matched_initial_wave": 16,
            "scope_verification": scope(stages["control"], stages["two-wave"], wrapper_sha), **output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--input-tokens", type=int, choices=(131072, 262144), default=262144)
    args = parser.parse_args()
    wrapper_sha = COLD128_WRAPPER_SHA if args.input_tokens == 131072 else WRAPPER_SHA
    print(json.dumps(audit(args.job.resolve(strict=True), args.tools.resolve(strict=True), args.input_tokens, wrapper_sha),
                     indent=2, allow_nan=False))
