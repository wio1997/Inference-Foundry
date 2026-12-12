"""Bind valid sampled memory observations to selected benchmark windows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def audit(job, snapshots):
    source = snapshots.read_bytes()
    rows = [json.loads(line) for line in source.splitlines() if line.strip()]
    results = {}
    for arm in ("two-wave", "control"):
        path = job / f"{arm}.path"
        if not path.exists():
            continue
        stage = Path(path.read_text().strip()).resolve(strict=True)
        stage.relative_to(job)
        valid = [row for row in rows if row["mode"] == arm and row["npu_smi_exit"] == 0
                 and row["ownership_verified"] and row["foreign"] == 0
                 and row["owned"] >= 16 and len(row["hbm_used_mib"]) == 16]
        accepted = list((stage / "runtime/results/sglang").glob("*/accepted_phases.json"))

        def summarize(samples):
            return {"samples": len(samples),
                    "sampled_peak_mib_on_any_logical_device": max(
                        (max(r["hbm_used_mib"]) for r in samples), default=None)}

        phases = {"service_and_benchmark": summarize(valid)}
        if accepted:
            receipt, = accepted
            for phase in json.loads(receipt.read_bytes())["phase_checks"]:
                clock = phase["SQLite_timestamp_contract"]
                assert clock["SQLite_contained_by_CLI_wall"]
                first = clock["SQLite_first_request_wall"]
                last = clock["SQLite_last_request_wall"]
                matched = [r for r in valid if first <= r["start_wall_ns"] / 1e9 <= r["end_wall_ns"] / 1e9 <= last]
                phases[phase["phase"]] = summarize(matched)
        results[arm] = phases
    return {"scope": "Sampled npu-smi high-water marks from verified private devices; transient higher allocations may occur.",
            "source_sha256": sha256(source).hexdigest(), "arms": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("snapshots", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.job.resolve(strict=True), args.snapshots), indent=2, allow_nan=False))
