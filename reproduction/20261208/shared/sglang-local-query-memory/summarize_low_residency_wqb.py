"""Reduce TP4 event samples by the slowest rank for each matched trial."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


TIMES = ("device_ms", "synchronized_host_ms")
ARMS = ("head_exchange", "resident", "streamed", "collect_weight")


def timing(tests, metric):
    samples = len(tests[0]["timing"]["head_exchange"])
    assert samples > 0
    assert all(len(test["timing"][arm]) == samples for test in tests for arm in ARMS)
    maxima = {arm: [max(test["timing"][arm][trial][metric] for test in tests)
                    for trial in range(samples)] for arm in ARMS}
    return {
        "trials": samples,
        "max_rank_median": {arm: median(values) for arm, values in maxima.items()},
        "paired_saved_median": {
            arm: median(a - b for a, b in zip(maxima["head_exchange"], maxima[arm]))
            for arm in ("resident", "streamed")
        },
        "faster_paired_trials": {
            arm: sum(a > b for a, b in zip(maxima["head_exchange"], maxima[arm]))
            for arm in ("resident", "streamed")
        },
    }


def summarize(path):
    records = json.loads(path.read_bytes())
    assert records
    single_fields = ("prefix_end", "extension_sha256", "checkpoint_index_sha256",
                     "torch_npu", "stream_shared_buffer_bytes")
    signature = {key: records[0][key] for key in single_fields}
    assert all(row[key] == value for row in records for key, value in signature.items())
    cases = []
    for ratio in sorted({rank["ratio"] for rank in records}):
        ranks = sorted((r for r in records if r["ratio"] == ratio), key=lambda r: r["rank"])
        assert [r["rank"] for r in ranks] == list(range(4))
        layers = [case["layer"] for case in ranks[0]["tests"]]
        assert all([case["layer"] for case in rank["tests"]] == layers for rank in ranks)
        for idx, layer in enumerate(layers):
            tests = [rank["tests"][idx] for rank in ranks]
            assert all(case["restored_weight_equal"] and case["restored_scale_equal"] for case in tests)
            checks = [arms for case in tests for arms in case["parity"]]
            assert all(x[name]["bitwise_equal"] and x[name]["max_abs_error"] == 0
                       for x in checks for name in ("resident", "streamed"))
            cases.append({"ratio": ratio, "layer": layer, "bitwise_matches_per_arm": len(checks),
                          "timing": {name: timing(tests, name) for name in TIMES}})
    return {
        "scope": "A3 TP4 actual W8A8 checkpoint weights with deterministic synthetic query/KV. "
                 "Dynamic Q projection, RMSNorm, RoPE, actual collectives and SparseFlashMla return. "
                 "No full-engine performance result.",
        **signature,
        "rank_samples_sha256": sha256(path.read_bytes()).hexdigest(),
        "scratch_scope": "One dense gather and BF16 scales per rank. "
                         "INT8 format conversion and matmul temporaries use additional device memory.",
        "cases": cases,
    }


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("samples", type=Path)
    print(json.dumps(summarize(arguments.parse_args().samples), indent=2, allow_nan=False))
