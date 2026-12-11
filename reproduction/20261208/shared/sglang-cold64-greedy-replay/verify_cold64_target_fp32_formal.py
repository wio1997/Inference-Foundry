"""Audit the cold 64K target Verify FP32 formal window against pinned controls."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
import shlex

from stage_cold64_layer_replay import normalized_launch


SELECTED = "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714"
PATTERN = rb"TASK18_FP32_TARGET_VERIFY_REDUCTION rank=(\d+) rows=(\d+)"


def launch_arguments(stage):
    return normalized_launch(shlex.split((stage / "launch.sh").read_text()), stage)


def evidence(job, scoped_job, original, tools, scoped_pin, replay, selected_preflight=None):
    assert (job / "trial.exit").read_text().strip() == "0"
    assert (scoped_job / "queue.exit").read_text().strip() == "0"
    candidate = Path((job / "candidate.path").read_text().strip())
    control = Path((scoped_job / "candidate.path").read_text().strip())
    arguments = launch_arguments(candidate)
    selected_prefill = selected_preflight is not None
    assert arguments == launch_arguments(original if selected_prefill else control)
    assert not any(arg.startswith("SGLANG_DSPARK_DEBUG_DUMP=") for arg in arguments)
    launch = json.loads((job / "launch-contrast.json").read_bytes())
    assert launch["target_verify_fp32"] and launch["scoped_all_reduce"] != selected_prefill
    assert launch.get("selected_prefill_fp32", False) == selected_prefill
    assert not launch["row_reduce_scatter"] and launch["hccl_deterministic"] is None
    source = selected_preflight["changed_files"] if selected_prefill else replay["candidate_changed_files"]
    assert launch["changed_files"] == source
    assert all(sha256((candidate / name).read_bytes()).hexdigest() == digest
               for name, digest in launch["changed_files"].items())

    hits = defaultdict(set)
    log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
    for match in re.finditer(PATTERN, log):
        rank, rows = map(int, match.groups())
        hits[rank].add(rows)
    assert set(hits) == set(range(16)) and all(20 in widths <= {5, 10, 15, 20} for widths in hits.values())
    exchange = json.loads((job / "formal-exchange-hits.json").read_bytes())
    assert set(map(int, exchange["npu_decode_graph_log_counts_by_dp_group"])) == set(range(4))

    read_formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    audit = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    score = run_path(str(tools / "compare_cold64_scheduler_shm.py"))["compare"]
    return {
        "against_scoped_control": score(job, control, audit, read_formal, load_times, phases, scoped_pin),
        "against_current_selected": score(job, original, audit, read_formal, load_times, phases, SELECTED),
        "target_verify_callback_rows_by_rank": {rank: sorted(widths) for rank, widths in sorted(hits.items())},
        "formal_decode_graph_log_counts_by_dp": exchange["npu_decode_graph_log_counts_by_dp_group"],
        "selected_prefill": selected_prefill,
        "scoring_recipe_has_native_replay_dump": False,
        "server_log_sha256": sha256(log).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "scoped_job", "original", "tools", "replay"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scoped-sha256", required=True)
    parser.add_argument("--selected-preflight", type=Path)
    args = parser.parse_args()
    preflight = json.loads(args.selected_preflight.read_bytes()) if args.selected_preflight else None
    proof = evidence(args.job, args.scoped_job, args.original, args.tools,
                     args.scoped_sha256, json.loads(args.replay.read_bytes()), preflight)
    print(json.dumps(proof, indent=2, allow_nan=False))
