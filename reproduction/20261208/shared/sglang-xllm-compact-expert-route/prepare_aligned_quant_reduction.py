"""Keep the xLLM W8A8 row maximum's vector operands block-aligned."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random


REFERENCE = "e9f27916698ea63b8465eefc9c3b290adb2773a5a6e187f38ba66d0fd15be3d8"
ORIGINAL = """      uint32_t reduceWidth = halfTileColumn;
      while (reduceWidth >
"""
ALIGNED = """      uint32_t reduceWidth = halfTileColumn;
      if (halfTileColumn % colNumPerCompute == 0) {
        uint32_t powerOfTwoWidth = colNumPerCompute;
        while (powerOfTwoWidth <= halfTileColumn / 2) {
          powerOfTwoWidth *= 2;
        }
        const uint32_t tailWidth = halfTileColumn - powerOfTwoWidth;
        if (tailWidth > 0) {
          for (uint32_t rowIdx = 0; rowIdx < tileRow; ++rowIdx) {
            auto row = ubMax[rowIdx * halfTileColumn];
            AscendC::Max(row, row, row[powerOfTwoWidth], tailWidth);
          }
          AscendC::PipeBarrier<PIPE_V>();
        }
        reduceWidth = powerOfTwoWidth;
      }
      while (reduceWidth >
"""
ORIGINAL_MASK = """                     ubMax[reduceWidth],
                     mask,
"""
ROW_MASK = """                     ubMax[reduceWidth],
                     tileRow * elementPerBlk,
"""


def render(raw, bound_rows=False):
    assert sha256(raw).hexdigest() == REFERENCE
    source = raw.decode()
    assert source.count(ORIGINAL) == 1
    source = source.replace(ORIGINAL, ALIGNED, 1)
    if bound_rows:
        assert source.count(ORIGINAL_MASK) == 1
        source = source.replace(ORIGINAL_MASK, ROW_MASK, 1)
    return source


def folding(seed=18):
    """Check the folding plan, including a maximum placed in the tail."""
    rng = Random(seed)
    count = 0
    for width in (64, 128, 192, 320, 576, 768, 1152, 1536, 2048):
        for location in (0, width // 2, width - 1):
            values = [rng.randrange(-32, 64) for _ in range(width)]
            values[location] = 1000
            folded = values.copy()
            stride = 64
            while stride <= width // 2:
                stride *= 2
            assert stride * 4 % 32 == 0
            for i in range(width - stride):
                folded[i] = max(folded[i], folded[stride + i])
            while stride > 64:
                stride //= 2
                assert stride * 4 % 32 == 0
                for i in range(stride):
                    folded[i] = max(folded[i], folded[stride + i])
            assert max(folded[:stride]) == max(values)
            count += 1
    return count


def row_mask_layout():
    """Model the repeated blocks in the 1017 float Max operation."""
    element_per_block = 8
    row_width = 1152
    rows = min(8, (176 * 1024 // 11) // (2 * row_width))
    assert rows == 7
    allocation = rows * row_width

    def last_column_touched(active_mask, reduction_half):
        selected_rows = active_mask // element_per_block
        return (selected_rows - 1) * row_width + 2 * reduction_half - 1

    widths = (512, 256, 128, 64)
    assert all(last_column_touched(64, width) >= allocation for width in widths)
    active_mask = rows * element_per_block
    limits = [last_column_touched(active_mask, width) for width in widths]
    assert all(0 <= limit < allocation for limit in limits)
    return {"tile_rows": rows, "row_stride_floats": row_width,
            "original_mask": 64, "bounded_mask": active_mask,
            "max_floats": allocation, "largest_bounded_index": max(limits)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bound-rows", action="store_true")
    args = parser.parse_args()
    candidate = render(args.original.read_bytes(), args.bound_rows)
    args.output.write_text(candidate)
    receipt = {
        "reference_sha256": REFERENCE,
        "candidate_sha256": sha256(candidate.encode()).hexdigest(),
        "observed_1017_width": 1152,
        "original_unaligned_float_offset": 36,
        "original_unaligned_byte_offset": 144,
        "checked_maxima": folding(),
        "scope": "CPU validates exact row maxima and aligned offsets. The source uses the original UB allocation.",
    }
    if args.bound_rows:
        receipt["row_mask"] = row_mask_layout()
    print(json.dumps(receipt, indent=2))
