"""Summarize paired TP4 rounds using the slowest rank in each sample."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ARMS = ("current", "serial_waves", "overlapped_waves")


def source(job):
    assert (job / "pipeline.exit").read_text().strip() == "0"
    files = [(job / f"rank-{rank}.json").read_bytes() for rank in range(4)]
    bodies = [json.loads(raw) for raw in files]
    assert [body["rank"] for body in bodies] == list(range(4))
    assert {(body["query_rows"], body["wave_rows_on_receiver"]) for body in bodies} == {(8192, 1024)}
    extensions = {body["extension_sha256"] for body in bodies}
    assert extensions == {"601ae0f13cc8f9326d0ac8c450d72cfdbc48d6b1074b28a4c61f101d46120b32"}
    return dict(enumerate(sha256(raw).hexdigest() for raw in files)), bodies


def summarize_case(records):
    case, = {(r["prefix_end"], r["ratio"]) for r in records}
    count, = {len(row["samples"][arm]) for row in records for arm in ARMS}
    assert count > 1
    equality = {}
    for arm in ARMS[1:]:
        witnesses = [r["parity"][trial][arm] for r in records for trial in ("0", "1")]
        equality[arm] = {"bitwise_equal_checks": sum(v["bitwise_equal"] for v in witnesses),
                         "checks": len(witnesses),
                         "max_abs_error": max(v["max_abs_error"] for v in witnesses)}
    clocks = {}
    for clock in ("device_ms", "synchronized_host_ms"):
        timing = {arm: [max(r["samples"][arm][idx][clock] for r in records) for idx in range(count)] for arm in ARMS}
        assert all(min(series) > 0 for series in timing.values())
        clocks[clock] = {
            "median": {arm: median(timing[arm]) for arm in ARMS},
            "paired_delta_to_current": {
                arm: {"median": median(b - a for a, b in zip(timing["current"], timing[arm])),
                      "faster_samples": sum(b < a for a, b in zip(timing["current"], timing[arm]))}
                for arm in ARMS[1:]
            },
            "slowest_rank_by_round": timing,
        }
    return {"prefix_end": case[0], "ratio": case[1], "samples": count,
            "parity": equality, "timings": clocks}


def summarize(job):
    pins, ranks = source(job)
    assert len({len(rank["cases"]) for rank in ranks}) == 1
    cases = [summarize_case(group) for group in zip(*(rank["cases"] for rank in ranks))]
    assert cases
    return {"scope": "One A3 TP4 group. Device and host timings for complete input and return exchange, transposes, and sparse kernel. Identical deterministic synthetic values; metadata prepared outside timing.",
            "rank_receipt_sha256": pins, "cases": cases}


def summarize_grid(grid, early_ratio1, early_ratio2, raw_output):
    assert (grid / "grid.exit").read_text().strip() == "0"
    assert (early_ratio1 / "pipeline.exit").read_text().strip() == "1"
    log = (early_ratio1 / "pipeline.log").read_text(errors="replace")
    assert log.index("measured prefix 8192, ratio 1") < log.index("kernelName=SparseFlashMlaMetadata")
    raw = [(early_ratio1 / f"rank-{rank}.json").read_bytes() for rank in range(4)]
    ranks = [json.loads(item) for item in raw]
    assert [rank["rank"] for rank in ranks] == list(range(4)) and all(len(rank["cases"]) == 1 for rank in ranks)
    case = summarize_case([rank["cases"][0] for rank in ranks])
    case["receipt_sha256"] = [sha256(item).hexdigest() for item in raw]
    case["terminal_scope"] = "Synchronized, complete 8192 ratio 1 measurement before metadata failure at the next prefix."
    cases = [case]
    evidence = [{"prefix_end": 8192, "ratio": 1, "ranks": ranks}]
    jobs = [early_ratio2] + [Path(line.split("\t")[2]) for line in (grid / "cases.tsv").read_text().splitlines()]
    for job in jobs:
        pins, rows = source(job)
        assert all(len(rank["cases"]) == 1 for rank in rows)
        case = summarize_case([rank["cases"][0] for rank in rows])
        case["receipt_sha256"] = pins
        cases.append(case)
        evidence.append({"prefix_end": case["prefix_end"], "ratio": case["ratio"], "ranks": rows})
    assert [(v["prefix_end"], v["ratio"]) for v in cases] == [(end, ratio) for end in (8192, 32768, 65536) for ratio in (1, 2)]
    raw_output.write_text(json.dumps(evidence, separators=(",", ":"), allow_nan=False) + "\n")
    return {"scope": "One A3 TP4 group, same deterministic causal rows. Sparse kernel, both exchanges and transposes are timed; metadata is prepared before timing.",
            "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--grid-inputs", type=Path, nargs=3, metavar=("EARLY_RATIO1", "EARLY_RATIO2", "RANK_OUTPUT"))
    args = parser.parse_args()
    out = summarize(args.job) if args.grid_inputs is None else summarize_grid(args.job, *args.grid_inputs)
    print(json.dumps(out, indent=2, allow_nan=False))
