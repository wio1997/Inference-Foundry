"""Audit only the same-standby cold-64K control and local-query candidate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import shlex

from audit_local_prefill_query_formal import QUALITY, activation


def audit(root, tools):
    assert (root / "pair.exit").read_text().strip() == "0"
    control, candidate = (root / role for role in ("control", "candidate"))
    assert all((path / "formal.exit").read_text().strip() == "0" for path in (control, candidate))
    rebind = json.loads((root / "peer-rebind.json").read_bytes())
    assert rebind["control"]["model_index_sha256"] == rebind["candidate"]["model_index_sha256"]
    for role, stage in (("control", control), ("candidate", candidate)):
        assert sha256((stage / "launch.sh").read_bytes()).hexdigest() == rebind[role]["rebound_launch_sha256"]
        assert sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest() == QUALITY
    base_args, experiment_args = (shlex.split((p / "launch.sh").read_text()) for p in (control, candidate))
    assert base_args[-1] == experiment_args[-1]
    flag = "SGLANG_TASK18_LOCAL_PREFILL_QUERY=1"
    assert flag not in base_args and experiment_args.count(flag) == 1

    helpers = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    times = run_path(str(control / "runtime/analyze_stream_timeline.py"))["load_times"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    records, origins, metrics, windows = {}, {}, {}, {}
    for role, stage in (("control", control), ("candidate", candidate)):
        accepted = helpers["accepted"](stage)
        requests, source = reader(accepted, times, 65536)
        records[role] = requests
        origins[role] = source
        windows[role] = phases(requests)
        metrics[role] = helpers["latency"](accepted, sum(windows[role].values()))
    assert records["control"].keys() == records["candidate"].keys()
    waves = [set(sorted(rows, key=lambda key: rows[key][0])[:16]) for rows in records.values()]
    assert waves[0] == waves[1]
    phase, = (row for row in json.loads(helpers["accepted"](candidate).read_bytes())["phase_checks"]
              if row["phase"] == "formal" and row["input_tokens"] == 65536)
    clock = phase["SQLite_timestamp_contract"]
    log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
    return {"scope": "Paired cold-64K comparison on one standby 910C host. Selected main-host matrix is independent.",
            "matched_frozen_requests": len(records["control"]), "fixed_answer_sha256": QUALITY,
            "accepted_by_role_sha256": origins, "metrics": metrics, "client_phase_seconds": windows,
            "candidate_log_sha256": sha256(log).hexdigest(),
            "activation": activation(log, clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tools", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
