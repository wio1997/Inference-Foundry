"""Audit the actual selected DeepInfer and vLLM formal streams by tier."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median


def first_times(rows):
    order = sorted(rows, key=lambda key: rows[key][0])
    return order, rows[order[0]][0]


def matched_comparison(deep, vllm):
    if len(deep) != 32 or deep.keys() != vllm.keys():
        raise ValueError("Expected identical frozen inputs for the two arms")
    d, d0 = first_times(deep)
    v, v0 = first_times(vllm)
    first = set(d[:16]) & set(v[:16])
    candidate_tail = max(deep, key=lambda key: deep[key][-1])
    baseline_tail = max(vllm, key=lambda key: vllm[key][-1])
    pairs = []
    for role, key in (("deepinfer_last", candidate_tail), ("vllm_last", baseline_tail)):
        a, b = deep[key], vllm[key]
        pairs.append({
            "role": role,
            "input_sha256": key,
            "deepinfer_submit_s": a[0] - d0,
            "vllm_submit_s": b[0] - v0,
            "deepinfer_post_first_s": a[-1] - a[1],
            "vllm_post_first_s": b[-1] - b[1],
        })
    return {
        "same_initial_requests": len(first),
        "initial_ttft_delta_median_s": (
            median((deep[k][1] - deep[k][0]) - (vllm[k][1] - vllm[k][0]) for k in first) if first else None
        ),
        "refill_submit_delta_median_s": median((deep[k][0] - d0) - (vllm[k][0] - v0) for k in d[16:]),
        "post_first_delta_median_s": median((deep[k][-1] - deep[k][1]) - (vllm[k][-1] - vllm[k][1]) for k in d),
        "tail_matches": pairs,
    }


def selected_native(root, length, reads, load_times):
    path = root / f"formal_{length}_validated.json"
    raw = path.read_bytes()
    document = json.loads(raw)
    r = document["request"]
    if (r["phase"], r["input_tokens"], r["successful"], r["output_tokens"], r["max_concurrency"]) != (
        "formal", length, 32, 1024, 16
    ):
        raise ValueError("The native load differs from the selected formal protocol")
    if not (document["steady_activity_passed"] and r["exact_actual_inputs_match_shared_dataset"]):
        raise ValueError("The selected DeepInfer window is not qualified")
    return reads(root, r, load_times), sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for name in ("matrix", "inputs", "vllm_receipt", "stream_tools", "timeline", "gap_tools"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    matrix_data = args.matrix.read_bytes()
    matrix = json.loads(matrix_data)
    selection = {row["input_tokens"]: row for row in matrix["profiles"]}
    native = json.loads(args.inputs.read_text())
    tools = run_path(str(args.stream_tools))
    loader = run_path(str(args.timeline))["load_times"]
    measure = run_path(str(args.gap_tools))["measure"]
    results = []
    for length in (32768, 65536, 131072, 262144):
        expected = selection[length]["measured"]
        deep, deep_sha = selected_native(Path(native[str(length)]), length, tools["read_streams"], loader)
        vllm, vllm_sha = tools["formal"](args.vllm_receipt, loader, length)
        match = matched_comparison(deep, vllm)
        target = expected["vllm"]["output_tps"]
        windows = {}
        for label, data in (("deepinfer", deep), ("vllm", vllm)):
            analysis = measure(list(data.values()), target)
            if not math.isclose(analysis["formal_output_tps"], expected[label]["output_tps"], abs_tol=1e-6):
                raise ValueError(f"The {label} stream windows differ from the selection at {length}")
            windows[label] = analysis
        results.append({"input_tokens": length, "native_formal_sha256": deep_sha, "vllm_accepted_sha256": vllm_sha,
                        "matched_requests": match, "windows": windows})
    print(json.dumps({"matrix_sha256": sha256(matrix_data).hexdigest(),
                      "scope": "Same-host selected windows, matched frozen inputs, no new benchmark. Gap compression preserves the other client phases and is only a scheduling counterfactual.",
                      "profiles": results}, indent=2))


if __name__ == "__main__":
    main()
