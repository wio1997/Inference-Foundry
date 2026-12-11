"""Verify the prefill-query projection and communication comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def summary(grid, projection, samples):
    assert (grid / "grid.exit").read_text().strip() == "0"
    raw_projection = projection.read_bytes()
    reference = json.loads(raw_projection)
    weight_sha, = (row["weight_sha256"] for row in reference["layers"] if row["layer"] == 19)
    results, evidence = [], []
    for item in (grid / "cases.tsv").read_text().splitlines():
        end, ratio, folder = item.split("\t")
        end, ratio, job = int(end), int(ratio), Path(folder)
        assert (job / "pipeline.exit").read_text().strip() == "0"
        raw = [(job / f"rank-{rank}.json").read_bytes() for rank in range(4)]
        ranks = [json.loads(payload) for payload in raw]
        assert [(r["rank"], r["prefix_end"], r["ratio"], r["weight_sha256"]) for r in ranks] == [
            (rank, end, ratio, weight_sha) for rank in range(4)
        ]
        assert {r["extension_sha256"] for r in ranks} == {"601ae0f13cc8f9326d0ac8c450d72cfdbc48d6b1074b28a4c61f101d46120b32"}
        checks = [check for r in ranks for check in r["parity"]]
        assert len(checks) == 8 and all(check["bitwise_equal"] and check["max_abs_error"] == 0 for check in checks)
        row = {"prefix_end": end, "ratio": ratio, "bitwise_equal_checks": len(checks),
               "rank_sha256": [sha256(payload).hexdigest() for payload in raw], "timing": {}}
        for field in ("device_ms", "synchronized_host_ms"):
            durations = [[max(r["timings"][arm][i][field] for r in ranks) for i in range(8)]
                         for arm in ("current", "local_query")]
            assert all(min(values) > 0 for values in durations)
            current, candidate = durations
            row["timing"][field] = {
                "current_median": median(current), "local_query_median": median(candidate),
                "paired_median_saved": median(a - b for a, b in zip(current, candidate)),
                "faster_samples": sum(a > b for a, b in zip(current, candidate)), "samples": len(current),
            }
        results.append(row)
        evidence.append({"prefix_end": end, "ratio": ratio, "ranks": ranks})
    assert [(row["prefix_end"], row["ratio"]) for row in results] == [(65536, 1), (65536, 2)]
    samples.write_text(json.dumps(evidence, separators=(",", ":"), allow_nan=False) + "\n")
    return {"scope": "Actual layer-19 W8A8 WQ_B weights, same synthetic replicated input on TP4, real sparse operator and collectives. No model RoPE or scheduler timing.",
            "projection_proof_sha256": sha256(raw_projection).hexdigest(), "cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("projection", type=Path)
    parser.add_argument("samples", type=Path)
    print(json.dumps(summary(**vars(parser.parse_args())), indent=2, allow_nan=False))
