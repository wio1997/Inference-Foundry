"""Compare group-limiting event time and shape coverage across cold Prefill widths."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


SHAPES = {(8192, 65536), (10240, 61440), (12288, 61440), (4096, 65536)}
ROUTES = ("head_exchange", "local_query", "compact_return")
METRICS = ("device_ms", "synchronized_host_ms")


def inspect(records):
    assert sorted(row["rank"] for row in records) == list(range(4))
    assert len(records) == 4
    rows, end = records[0]["query_rows"], records[0]["prefix_end"]
    assert (rows, end) in SHAPES
    fields = ("extension_sha256", "model_index_sha256", "torch_npu", "ratio")
    signature = {k: records[0][k] for k in fields}
    for rank in records:
        assert (rank["query_rows"], rank["prefix_end"], rank["local_query_rows"]) == (rows, end, rows // 4)
        assert all(rank[k] == signature[k] for k in fields)
    counts = {len(r["timing"][arm]) for r in records for arm in ROUTES}
    trials, = counts
    assert trials == 8
    measured = {}
    for metric in METRICS:
        slow = {arm: [max(r["timing"][arm][i][metric] for r in records) for i in range(trials)]
                for arm in ROUTES}
        measured[metric] = {
            "slowest_rank_median": {arm: median(x) for arm, x in slow.items()},
            "paired_savings_against_head_exchange": {
                arm: median(x - y for x, y in zip(slow["head_exchange"], slow[arm]))
                for arm in ROUTES[1:]
            },
        }
    comparisons = {}
    for arm in ROUTES[1:]:
        checks = [case[arm] for rank in records for case in rank["compared_outputs"]]
        comparisons[arm] = {"equal_bf16_results": sum(check["bitwise_equal"] for check in checks),
                            "comparisons": len(checks),
                            "max_abs_error": max(check["max_abs_error"] for check in checks)}
    return {"query_rows":rows,"prefix_end":end,"local_rows":rows // 4,"runtime":signature,
            "parity":comparisons,"timing":measured}


def audit(root):
    def load(stage):
        assert (stage / "pipeline.exit").read_text().strip() == "0"
        return [json.loads((stage / f"rank-{rank}.json").read_bytes()) for rank in range(4)]

    per_width = {}
    for width, end in sorted(SHAPES):
        row = inspect(load(root / f"width-{width}"))
        assert row["query_rows"] == width and row["prefix_end"] == end
        assert all(d["equal_bf16_results"] == d["comparisons"] == 8 for d in row["parity"].values())
        per_width[width] = row
    runtime = per_width[8192]["runtime"]
    assert runtime["ratio"] == 2 and all(row["runtime"] == runtime for row in per_width.values())

    strict = {}
    for ratio in (1, 2):
        raw = load(root / f"strict-ratio-{ratio}")
        assert all(row["comparison_storage_bits"] and row["ratio"] == ratio for row in raw)
        for rank in raw:
            assert all(result["bitwise_equal"] and result["max_abs_error"] == 0
                       for case in rank["compared_outputs"] for result in case.values())
        strict[ratio] = inspect(raw)

    def score(width, path):
        return per_width[width]["timing"]["device_ms"]["slowest_rank_median"][path]

    plans = {}
    for width, full, tail in ((8192, 8, 0), (10240, 6, 1), (12288, 5, 1)):
        assert width * full + 4096 * tail == 65536
        plans[width] = full * score(width, "compact_return") + tail * score(4096, "local_query")
    return {
        "scope":"One real-weight attention layer and the existing TP4 device kernels, with deterministic synthetic Q and KV.",
        "ordinary_comparison":"Direct torch.equal on BF16 outputs.",
        "strict_comparison":"Contiguous BF16 views read through int16 to compare storage bits.",
        "ordinary_probe_source_sha256":"68039ebe3100a541078b24230d22651c481097b1283709d513aa1154e8505db0",
        "strict_probe_source_sha256":"bfc9bd95c251bae1b8f73529fcc3e3d461ea6565609252bd69fae1c2f2207610",
        "per_width":per_width,
        "strict_12288":strict,
        "approximate_attention_component_ms_per_64K_request":plans,
        "approximate_component_scope":"Full chunks charge one representative late-prefix compact sample. "
                                      "A 4096 tail uses the faster local-query sample. This arithmetic omits "
                                      "MoE, scheduling, and varying prefix lengths.",
        "rank_receipts_sha256":{path.relative_to(root).as_posix():sha256(path.read_bytes()).hexdigest()
                                for path in sorted(root.rglob("rank-*.json"))},
    }

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(audit(p.parse_args().root.resolve(strict=True)), indent=2, allow_nan=False))
