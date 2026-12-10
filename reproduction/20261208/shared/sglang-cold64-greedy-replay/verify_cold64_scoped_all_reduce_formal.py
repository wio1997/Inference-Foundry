"""Score the scoped AllReduce arm against the same frozen cold-64K controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
import shlex

from stage_cold64_layer_replay import normalized_launch


ORIGINAL = "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714"


def evidence(job, original, global_job, tools):
    assert (job / "queue.exit").read_text().strip() == "0"
    scoped = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    global_stage = Path((global_job / "candidate.path").read_text().strip()).resolve(strict=True)
    candidate_accepted, = scoped.glob("runtime/results/sglang/*/accepted_phases.json")
    global_accepted, = global_stage.glob("runtime/results/sglang/*/accepted_phases.json")
    candidate_pin = sha256(candidate_accepted.read_bytes()).hexdigest()
    global_pin = sha256(global_accepted.read_bytes()).hexdigest()
    launch = json.loads((job / "launch-contrast.json").read_bytes())
    candidate_args = (scoped / "launch.sh").read_text()
    assert sha256(candidate_args.encode()).hexdigest() == launch["candidate_launch_sha256"]
    assert launch["scoped_all_reduce"] is True and launch["row_reduce_scatter"] is False
    assert launch["hccl_deterministic"] is None
    assert sorted(Path(name).name for name in launch["changed_files"]) == ["deepseek_v4.py", "hc_row_shard.py"]
    original_args = normalized_launch(shlex.split((original / "launch.sh").read_text()), original)
    assert normalized_launch(shlex.split(candidate_args), scoped) == original_args
    hits = json.loads((job / "scoped-all-reduce-formal-hits.json").read_bytes())
    assert hits["accepted_sha256"] == candidate_pin
    rows = hits["formal_hits_by_rank"]
    assert set(map(int, rows)) == set(range(16))
    for entries in rows.values():
        calls = [entry["calls"] for entry in entries]
        assert calls and calls == sorted(set(calls))
        assert all(entry["rows"] > 0 and entry["rows"] % 4 == 0 for entry in entries)

    read_formal = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load_times = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    overlap = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    score = run_path(str(tools / "compare_cold64_scheduler_shm.py"))["compare"]
    cohorts = run_path(str(tools / "audit_cold64_request_cohorts.py"))
    decode = run_path(str(tools / "audit_cold128_decode_phase.py"))["classify"]
    candidate_cohorts = cohorts["read"](scoped, read_formal, load_times)
    global_cohorts = cohorts["read"](global_stage, read_formal, load_times)
    return {
        "scoped_vs_original": score(job, original, overlap, read_formal, load_times, phases, ORIGINAL),
        "scoped_vs_global": score(job, global_stage, overlap, read_formal, load_times, phases, global_pin),
        "scoped_vs_global_request_cohorts": cohorts["compare"](global_cohorts, candidate_cohorts),
        "formal_scoped_path_samples_by_rank": {rank: len(entries) for rank, entries in rows.items()},
        "scoped_decode_intervals": decode(scoped, job / "qualified-sqlite.json", input_tokens=65536),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "original", "global_job", "tools"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(evidence(a.job, a.original, a.global_job, a.tools), indent=2, allow_nan=False))
