"""Independently qualify and compare the two deterministic cold-64K arms."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import shlex

from stage_cold64_layer_replay import normalized_launch


ORIGINAL = "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714"


def completed_arm(job):
    assert (job / "trial.exit").read_text().strip() == "0"
    candidate = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    assert (candidate / "formal.exit").read_text().strip() == "0"
    accepted, = candidate.glob("runtime/results/sglang/*/accepted_phases.json")
    arm = json.loads((job / "launch-contrast.json").read_bytes())
    launch = (candidate / "launch.sh").read_bytes()
    assert sha256(launch).hexdigest() == arm["candidate_launch_sha256"]
    args = shlex.split(launch.decode())
    assert args.count("HCCL_DETERMINISTIC=true") == 1
    marker = normalized_launch(args, candidate)
    return candidate, sha256(accepted.read_bytes()).hexdigest(), arm, marker


def evidence(pair, original, tools, control_only=False):
    read_formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    overlap = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    score = run_path(str(tools / "compare_cold64_scheduler_shm.py"))["compare"]
    cohorts = run_path(str(tools / "audit_cold64_request_cohorts.py"))
    decode = run_path(str(tools / "audit_cold128_decode_phase.py"))["classify"]

    def compare(job, reference, pin):
        return score(job, reference, overlap, read_formal, load_times, phases, pin)

    def read_cohorts(stage):
        return cohorts["read"](stage, read_formal, load_times)

    all_reduce = pair / "all-reduce"
    control, pin, proof, args = completed_arm(all_reduce)
    original_args = normalized_launch(shlex.split((original / "launch.sh").read_text()), original)
    set_hccl = args.index("HCCL_DETERMINISTIC=true")
    assert args[:set_hccl - 1] + args[set_hccl + 1:] == original_args
    assert proof["row_reduce_scatter"] is False
    out = {"deterministic_all_reduce_vs_original": compare(all_reduce, original, ORIGINAL)}
    if control_only:
        return out

    assert (pair / "pair.exit").read_text().strip() == "0"
    row_scatter = pair / "reduce-scatter"
    candidate, candidate_pin, candidate_proof, candidate_args = completed_arm(row_scatter)
    assert candidate_args == args and candidate_proof["row_reduce_scatter"] is True
    assert candidate_proof["reference_backend_sha256"] == proof["reference_backend_sha256"]
    hits = json.loads((pair / "row-scatter-formal-hits.json").read_bytes())
    assert hits["accepted_sha256"] == candidate_pin
    rows = hits["formal_hits_by_rank"]
    assert set(map(int, rows)) == set(range(16))
    for entries in rows.values():
        ordinals = [entry["calls"] for entry in entries]
        assert ordinals and ordinals == sorted(set(ordinals))
        assert all(entry["rows"] > 0 and entry["rows"] % 4 == 0 for entry in entries)
    out["reduce_scatter_vs_deterministic_all_reduce"] = compare(row_scatter, control, pin)
    out["request_cohorts"] = cohorts["compare"](read_cohorts(control), read_cohorts(candidate))
    out["row_reduce_scatter_formal_samples_by_rank"] = {rank: len(entries) for rank, entries in rows.items()}
    out["decode_report_intervals"] = {
        key: decode(stage, job / "qualified-sqlite.json", input_tokens=65536)
        for key, stage, job in (("all_reduce", control, all_reduce), ("reduce_scatter", candidate, row_scatter))
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pair", "original", "tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--control-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evidence(args.pair, args.original, args.tools, args.control_only), indent=2, allow_nan=False))
