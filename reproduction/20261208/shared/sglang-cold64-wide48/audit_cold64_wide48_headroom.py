"""Compare the cold 64K KV-headroom candidate to the inherited narrow control."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
import shlex

from stage_cold64_wide48 import BASE_ACCEPTED, FEATURE, NARROW, WIDE
from audit_local_prefill_query_formal import QUALITY
from stage_wide48_headroom import BASELINE_CAP, CANDIDATE_CAP, CAP_FLAG


TIME = rb"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\n]*?\] "
CONTRACTS = {
    "local_query":rb"TASK18_LOCAL_QUERY_HIT rank=(\d+) layer=(\d+) hits=\d+ rows=(\d+)",
    "compact_return":rb"TASK18_COMPACT_WO_A_HIT rank=(\d+) layer=(\d+) hits=\d+ rows=(\d+)",
    "wide_qli":rb"TASK18_WIDE48_QLI rank=(\d+) ratio=(\d+) mode=(\d+) rows=3072",
    "wide_fuseep":rb"TASK18_WIDE48_FUSEEP rank=(\d+) layer=(\d+) mode=(whole|split) rows=(\d+) max_receive=(\d+)",
}


def summarize_activation(log, first, last):
    intervals = {}
    for name, pattern in CONTRACTS.items():
        all_events, formal = set(), set()
        for stamp, *fields in re.findall(TIME + pattern, log):
            wall = datetime.strptime(stamp.decode(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            event = tuple(v.decode() for v in fields)
            all_events.add(event)
            if first <= wall and wall + 1 <= last:
                formal.add(event)
        def counts(events):
            by_path = Counter(event[2] for event in events)
            return {"distinct_markers_by_mode_or_local_rows":dict(sorted(by_path.items())),
                    "ranks":sorted({int(e[0]) for e in events})}
        intervals[name] = {"all_log_markers":counts(all_events),"formal_markers":counts(formal)}
    return intervals


def audit(candidate, control, tools, fresh_pair=None):
    assert (candidate / "formal.exit").read_text().strip() == "0"
    assert (control / "formal.exit").read_text().strip() == "0"
    proof = json.loads((candidate / "wide48-proof.json").read_bytes())
    assert proof["prior_accepted_sha256"] == BASE_ACCEPTED and proof["feature_flag"] == FEATURE
    for name, expected in proof["rendered_sources"].items():
        assert sha256((candidate / name).read_bytes()).hexdigest() == expected
    left,right = (shlex.split((path / "launch.sh").read_text()) for path in (control,candidate))
    capacity = proof["kv_capacity_experiment"]
    assert capacity["prior_launch_token_cap"] == BASELINE_CAP
    assert capacity["candidate_launch_token_cap"] == CANDIDATE_CAP
    prior_cap, candidate_cap = (f"{CAP_FLAG} {cap}" for cap in (BASELINE_CAP, CANDIDATE_CAP))
    assert FEATURE not in left and right.count(FEATURE) == 1
    assert left[-1].count(NARROW) == left[-1].count(prior_cap) == 1
    assert left[-1].replace(NARROW, WIDE, 1).replace(prior_cap, candidate_cap, 1) == right[-1]
    assert sha256((candidate / "launch.sh").read_bytes()).hexdigest() == proof["formal_launch_sha256"]
    audit_helpers = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    read = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load = run_path(str(control / "runtime/analyze_stream_timeline.py"))["load_times"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    metrics, evaluated, by_phase, receipts = {}, {}, {}, {}
    for name, stage in (("compact_32k_chunk",control),("compact_48k_chunk",candidate)):
        assert sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest() == QUALITY
        accepted = audit_helpers["accepted"](stage)
        evaluated[name], receipts[name] = read(accepted, load, 65536)
        by_phase[name] = phases(evaluated[name])
        metrics[name] = audit_helpers["latency"](accepted, sum(by_phase[name].values()))
    if fresh_pair:
        assert (fresh_pair / "pair.exit").read_text().strip() == "0"
        binding = json.loads((fresh_pair / "fresh-wide48-pair.json").read_bytes())
        assert control.resolve() == (fresh_pair / binding["narrow_stage"]).resolve()
        assert candidate.resolve() == (fresh_pair / binding["wide_stage"]).resolve()
        assert sha256((control / "launch.sh").read_bytes()).hexdigest() == binding["narrow_launch_sha256"]
        assert sha256((candidate / "launch.sh").read_bytes()).hexdigest() == binding["wide_launch_sha256"]
        assert binding["kv_capacity_experiment"] == capacity
    else:
        assert receipts["compact_32k_chunk"] == BASE_ACCEPTED
    a,b = evaluated.values()
    assert len(a) == 32 and a.keys() == b.keys()
    first_waves = [set(sorted(records,key=lambda key:records[key][0])[:16]) for records in (a,b)]
    targets = audit_helpers["TARGETS"]
    actual = metrics["compact_48k_chunk"]
    passes = {key:(actual[key] >= target if key == "output_tps" else actual[key] <= target)
              for key,target in targets.items()}
    raw = json.loads(audit_helpers["accepted"](candidate).read_bytes())
    row, = (record for record in raw["phase_checks"] if record["phase"] == "formal" and record["input_tokens"] == 65536)
    clock = row["SQLite_timestamp_contract"]
    log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
    return {"scope":"Same-host cold 64K viability check. Chunk width and KV token cap vary together.",
            "kv_capacity_experiment":capacity,"eligible_as_cap_matched_width_comparison":False,
            "matched_frozen_requests":len(a),"matched_first_wave_inputs":len(first_waves[0] & first_waves[1]),
            "fixed_answers_sha256":QUALITY,"accepted_sha256":receipts,"metrics":metrics,
            "client_phase_seconds":by_phase,"candidate_log_sha256":sha256(log).hexdigest(),
            "prior_matrix_thresholds":targets,"qualification_diagnostic_against_thresholds":passes,
            "width_activation":summarize_activation(log,clock["SQLite_first_request_wall"],clock["SQLite_last_request_wall"])}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("candidate","control","tools"):
        p.add_argument(key,type=Path)
    p.add_argument("--fresh-pair",type=Path,required=True)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2,allow_nan=False))
