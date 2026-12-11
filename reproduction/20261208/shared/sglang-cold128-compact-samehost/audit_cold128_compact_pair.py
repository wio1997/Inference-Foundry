"""Audit the cold-128K admitted launch and compact arm on the same fresh host."""

import argparse
import json
from pathlib import Path
from runpy import run_path
import shlex

from audit_compact_samehost import activation
from stage_cold128_compact_pair import REFERENCE, TIER, digest


def audit(root, tools):
    assert (root / "pair.exit").read_text().strip() == "0"
    proof = json.loads((root / "cold128-pair-proof.json").read_bytes())
    assert proof["profile"] == TIER
    candidate = root / "candidate"
    assert all(digest(candidate / name) == expected for name, expected in proof["candidate_sources"].items())
    base, trial = (shlex.split((root / role / "launch.sh").read_text())[-1] for role in ("control", "candidate"))
    assert base == trial
    accepted = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    scan = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    timeline = run_path(str(root / "control/runtime/analyze_stream_timeline.py"))["load_times"]
    separate = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    runs, clocks, outputs, receipts = {}, {}, {}, {}
    for role in ("control", "candidate"):
        stage = root / role
        assert (stage / "formal.exit").read_text().strip() == "0"
        assert digest(stage / "launch.sh") == proof[f"{role}_launch_sha256"]
        assert digest(stage / f"fixed-answer-{TIER}.json") == REFERENCE[f"fixed-answer-{TIER}.json"]
        receipt = accepted["accepted"](stage)
        receipts[role] = digest(receipt)
        samples, _ = scan(receipt, timeline, TIER)
        runs[role] = samples
        pieces = separate(samples)
        contents = json.loads(receipt.read_bytes())
        metric, = (r for r in contents["formal_metrics"] if r["input_tokens"] == TIER)
        duration = sum(pieces.values())
        output_tps = 32 * 1024 / duration
        assert abs(duration - metric["duration_s"]) < .001
        assert abs(output_tps - metric["aggregate_output_tokens_per_s"]) < .001
        inclusion = ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
        outputs[role] = {"metrics": {"output_tps":output_tps, **{key: metric[key] for key in inclusion}},
                         "client_phase_seconds": pieces}
        row, = (r for r in contents["phase_checks"]
                if r["phase"] == "formal" and r["input_tokens"] == TIER)
        clocks[role] = row["SQLite_timestamp_contract"]
    assert len(runs["control"]) == 32 and runs["control"].keys() == runs["candidate"].keys()
    first = [set(sorted(data, key=lambda key: data[key][0])[:16]) for data in runs.values()]
    clock = clocks["candidate"]
    measured_log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
    return {"scope": "Cold 128K, same-host control and local query plus compact WO_A.",
            "paired_first_wave_inputs": len(first[0] & first[1]), "paired_all_inputs": len(runs["control"]),
            "cold128_quality_sha256":REFERENCE[f"fixed-answer-{TIER}.json"], "accepted_sha256":receipts,
            "formal_metrics":outputs, "compact_activation":activation(
                measured_log,clock["SQLite_first_request_wall"],clock["SQLite_last_request_wall"])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tools", type=Path)
    print(json.dumps(audit(**vars(p.parse_args())), indent=2))
