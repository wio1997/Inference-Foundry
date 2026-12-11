"""Check complete TP4 compact-return samples at the slowest rank."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ARMS = ("full_return", "compact_serial", "compact_overlap")
EXACT_ARMS = ("full_return", "banded_contiguous", "banded_strided")


def summary(grid, samples):
    assert (grid / "grid.exit").read_text().strip() == "0"
    result, evidence = [], []
    for line in (grid / "cases.tsv").read_text().splitlines():
        end, ratio, location = line.split("\t")
        end, ratio = int(end), int(ratio)
        case = Path(location)
        assert (case / "pipeline.exit").read_text().strip() == "0"
        raw = [(case / f"rank-{rank}.json").read_bytes() for rank in range(4)]
        ranks = [json.loads(data) for data in raw]
        assert [(r["rank"], r["layer"], r["prefix_end"], r["ratio"]) for r in ranks] == [(i, 19, end, ratio) for i in range(4)]
        assert {r["checkpoint_index_sha256"] for r in ranks} == {"c32977056a3e8bb17d2330d566020f49ff65facb022c25035b8d3fcf5d2af3a2"}
        assert {r["extension_sha256"] for r in ranks} == {"601ae0f13cc8f9326d0ac8c450d72cfdbc48d6b1074b28a4c61f101d46120b32"}
        arms, = {tuple(r["timing"]) for r in ranks}
        assert arms in (ARMS, EXACT_ARMS)
        counts, = {len(r["timing"][mode]) for r in ranks for mode in arms}
        assert counts > 1
        parity = {}
        for name in arms[1:]:
            checks = [case[name] for rank in ranks for case in rank["parity"]]
            assert len(checks) == 8
            parity[name] = {"checks": len(checks), "bitwise_matches": sum(x["bitwise_equal"] for x in checks),
                            "max_abs_error": max(x["max_abs_error"] for x in checks)}
        clocks = {}
        for field in ("device_ms", "synchronized_host_ms"):
            values = {mode: [max(r["timing"][mode][idx][field] for r in ranks) for idx in range(counts)] for mode in arms}
            assert all(min(series) > 0 for series in values.values())
            clocks[field] = {"median": {mode: median(series) for mode, series in values.items()},
                             "paired_saved_relative_to_full_return": {
                                 mode: {"median_ms": median(a - b for a, b in zip(values["full_return"], values[mode])),
                                        "faster_samples": sum(a > b for a, b in zip(values["full_return"], values[mode]))}
                                 for mode in arms[1:]}}
        result.append({"prefix_end": end, "ratio": ratio, "timed_samples": counts, "parity": parity, "timings": clocks,
                       "proof_sha256": [sha256(data).hexdigest() for data in raw]})
        evidence.append({"prefix_end": end, "ratio": ratio, "ranks": ranks})
    assert [(case["prefix_end"], case["ratio"]) for case in result] == [(65536, 1), (65536, 2)]
    geometry = {(r["weight_scratch_bytes"], r["local_weight_bytes"], r["return_input_bytes"]["full"],
                 r["return_input_bytes"]["compact"]) for case in evidence for r in case["ranks"]}
    scratch, local, full, compact = next(iter(geometry))
    assert geometry == {(64 * 2**20, 16 * 2**20, 128 * 2**20, 32 * 2**20)}
    samples.write_text(json.dumps(evidence, separators=(",", ":"), allow_nan=False) + "\n")
    return {"scope": "One A3 TP4 group, actual layer-19 weights and deterministic synthetic inputs. Complete local query projection through WoA output, with inverse RoPE and all actual collectives. Metadata prebuilt.",
            "weight_scratch_bytes": scratch, "local_weight_bytes": local, "return_input_bytes": {"full": full, "compact": compact},
            "cases": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("samples", type=Path)
    print(json.dumps(summary(**vars(parser.parse_args())), indent=2, allow_nan=False))
