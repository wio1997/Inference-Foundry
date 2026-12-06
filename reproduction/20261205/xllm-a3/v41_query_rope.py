"""Apply the existing xLLM v4.1 RoPE to bounded slices of a fresh query."""

import torch


def try_apply_query_rope_(query: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor,
                          apply_rope) -> bool:
    """Rotate only the suffix of a newly projected query, using the stock math."""
    if (
        query.device.type not in ("npu", "privateuseone")
        or query.ndim != 3 or query.dtype != torch.bfloat16
        or not query.is_contiguous() or cos_sin_cache.ndim != 2
        or cos_sin_cache.size(1) != 64 or query.size(-1) < 64
        or query.numel() == 0 or positions.numel() != query.size(0)
        or query.device != cos_sin_cache.device or query.device != positions.device
    ):
        return False

    positions = positions.reshape(-1)
    rows = query.size(0)
    # Bound each FP32 suffix to 4 MiB before expanding the real/imag pair.
    rows_per_tile = max(1, min(512, (4 * 1024 * 1024) // (query.size(1) * 64 * 4)))
    for start in range(0, rows, rows_per_tile):
        end = min(start + rows_per_tile, rows)
        suffix = query[start:end, :, -64:]
        suffix.copy_(apply_rope(suffix, positions[start:end], cos_sin_cache))
    return True
