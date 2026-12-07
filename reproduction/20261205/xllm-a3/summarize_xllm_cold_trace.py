"""Read aggregate xLLM cold diagnostic phase markers without retaining prompts."""

import argparse
import json
from pathlib import Path
import re


MARK = re.compile(r"XLLM_COLD_TRACE stage=(?P<stage>[a-z_]+) rows=(?P<rows>\d+) "
                  r"layer=(?P<layer>-?\d+) monotonic_ns=(?P<time>\d+)")
PAIRS = (
    ("pre_attention", "layer_begin", "attention_enter"),
    ("attention", "attention_enter", "attention_exit"),
    ("pre_expert", "attention_exit", "expert_enter"),
    ("experts", "expert_enter", "expert_exit"),
    ("post_expert", "expert_exit", "layer_end"),
)


def duration(events, first, last):
    if first not in events or last not in events:
        return None
    start, end = events[first], events[last]
    if end["time_ns"] < start["time_ns"]:
        raise ValueError(f"Out-of-order diagnostic marker {first}/{last}")
    return (end["time_ns"] - start["time_ns"]) / 1e6


def windows(path):
    result = []
    current = None
    with path.open(errors="replace") as stream:
        for line in stream:
            match = MARK.search(line)
            if match is None:
                continue
            stage = match["stage"]
            row = {"rows": int(match["rows"]), "time_ns": int(match["time"])}
            layer = int(match["layer"])
            if stage == "model_begin" or current is None:
                current = {"model": {}, "layers": {}, "end_marker": None}
                result.append(current)
            events = current["model"] if layer < 0 else current["layers"].setdefault(layer, {})
            events[stage] = row
            current["end_marker"] = {"layer": layer, "stage": stage, "rows": row["rows"]}
    return result


def summarize(root):
    by_rank = {}
    for path in sorted(root.glob("rank-*.log")):
        rank = int(path.stem.split("-")[-1])
        rows = []
        for window in windows(path):
            model = window["model"]
            layers = {}
            for layer, stages in sorted(window["layers"].items()):
                durations = {}
                for name, first, last in PAIRS:
                    value = duration(stages, first, last)
                    if value is not None:
                        durations[name] = value
                layers[layer] = durations
            rows.append({
                "input_rows": model.get("model_begin", {}).get("rows"),
                "model_time_ms": duration(model, "model_begin", "model_end"),
                "metadata_time_ms": duration(model, "model_begin", "metadata_ready"),
                "sampled_layer_ms": layers,
                "last_marker": window["end_marker"],
            })
        if rows:
            by_rank[str(rank)] = rows
    return {
        "scope": "Diagnostic wall time with explicit device fences, not scored benchmark time.",
        "ranks_with_prefill_markers": len(by_rank),
        "by_rank": by_rank,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run), indent=2))
