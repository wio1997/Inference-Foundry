"""Decode the scope-limited CSA2 events from a real cold xLLM request."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics


START = "XLLM_COLD_CSA2_TRACE "
ROW = re.compile(
    r"layer=(\d+) ratio=(\d+) stage=([a-z0-9_]+) rows=(\d+)"
    r" capacity=(-?\d+) sequence=(-?\d+) monotonic_ns=(\d+)"
)


def duration(events, first, last):
    if first not in events:
        assert last not in events
        return None
    return round((events[last] - events[first]) / 1e6, 6)


def parse_rank(path):
    raw = path.read_bytes()
    current = {}
    intervals = []
    for line in raw.decode(errors="replace").splitlines():
        if not line.startswith(START):
            continue
        matched = ROW.fullmatch(line[len(START):])
        assert matched is not None
        layer, ratio, stage, rows, capacity, seq, clock = matched.groups()
        layer, ratio, rows, capacity, seq, clock = map(int, (layer, ratio, rows, capacity, seq, clock))
        if stage == "dispatch_enter":
            assert layer not in current
            current[layer] = {"ratio": ratio, "rows": rows, "events": {}, "capacity": -1}
        item = current[layer]
        events = item["events"]
        assert stage not in events and (not events or clock >= max(events.values()))
        assert item["ratio"] == ratio and item["rows"] == rows == 8192
        if capacity >= 0:
            assert seq == 0 and item["capacity"] in (-1, capacity)
            item["capacity"] = capacity
        events[stage] = clock
        if stage == "dispatch_exit":
            dense = duration(events, "dense_matmul_enter", "dense_matmul_exit")
            selected = duration(events, "selected_matmul_enter", "selected_matmul_exit")
            assert (dense is None) != (selected is None)
            entry = "selected_matmul_enter" if dense is None else "dense_matmul_enter"
            intervals.append({
                "layer": layer, "compression_ratio": ratio, "query_rows": rows, "key_capacity": item["capacity"],
                "dispatch_ms": duration(events, "dispatch_enter", "dispatch_exit"),
                "compressor_ms": duration(events, "compressor_enter", "compressor_exit"),
                "indexer_ms": duration(events, "indexer_enter", "indexer_exit"),
                "masked_attention_ms": duration(events, "masked_attention_enter", "masked_attention_exit"),
                "kv_preparation_ms": duration(events, "kv_enter", entry),
                "dense_matmul_ms": dense, "selected_matmul_ms": selected,
            })
            del current[layer]
    assert not current
    return {"rank_log_sha256": hashlib.sha256(raw).hexdigest(), "windows": intervals}


def summarize(run):
    client = json.loads((run / "cold32k-diagnostic.json").read_bytes())
    assert client["completed"] and client["diagnostic_only"]
    assert client["observed_input_tokens"] == 32768 and client["completion_tokens"] == 8
    ranks = {}
    for path in run.glob("rank-*.log"):
        found = parse_rank(path)
        if found["windows"]:
            ranks[int(path.stem.removeprefix("rank-"))] = found
    assert len(ranks) == 4
    groups = []
    for layer in (20, 39):
        for keys in (8192, 16384, 24576, 32768):
            selected = [interval for rank in ranks.values() for interval in rank["windows"]
                        if interval["layer"] == layer and interval["key_capacity"] == keys]
            assert len(selected) == len(ranks)
            median = {}
            for key in (name for name in selected[0] if name.endswith("_ms")):
                observed = [trace[key] for trace in selected if trace[key] is not None]
                median[key] = round(statistics.median(observed), 4) if observed else None
            groups.append({"layer": layer, "key_capacity": keys, "samples": len(selected), **median})
    return {
        "request": client, "ranks": ranks, "rank_medians": groups,
        "scope": "Single cold frozen request, 16 ranks, 32768 input and 8 output. Four TP rank timings are separate synchronized wall intervals; the medians cannot be summed across ranks or taken as official C16 scores.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run)))


if __name__ == "__main__":
    main()
