#!/usr/bin/env python3
"""Compare selected-row CSA2 attention with the existing dense masked score path."""

import argparse
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import torch
from probe_xllm_csa2_query_tile import load_baseline, run_attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    import xllm.python as runtime

    kernels = ModuleType("xllm.python.kernels")
    runtime.kernels = kernels
    sys.modules[kernels.__name__] = kernels
    from xllm.python.attention import csa2_attention as candidate

    torch.set_num_threads(1)
    baseline = load_baseline(args.baseline)
    samples = []
    for rows in (1, 33, 257, 513):
        for ratio in (0, 1, 2):
            a, dense_tiles = run_attention(baseline, rows, ratio)
            unchanged, gated_tiles = run_attention(candidate, rows, ratio)
            assert dense_tiles and gated_tiles
            torch.testing.assert_close(unchanged, a, rtol=0, atol=0)
            with patch.object(candidate, "_MIN_SELECTED_KEY_ROWS", 0):
                b, candidate_tiles = run_attention(candidate, rows, ratio)
            assert bool(candidate_tiles) == (rows < 32)
            torch.testing.assert_close(b, a, atol=1e-6, rtol=1e-5)
            samples.append({"query_rows": rows, "compression_ratio": ratio,
                            "output_max_abs_error": (a-b).abs().max().item()})
    print(json.dumps({
        "scope": "Actual CPU CSA2 attention with synthetic SWA/C1/C2, non-selected masks, and duplicate explicit picks",
        "comparisons": samples,
        "accelerator_kernel_or_end_to_end_measured": False,
    }, indent=2))


if __name__ == "__main__":
    main()
