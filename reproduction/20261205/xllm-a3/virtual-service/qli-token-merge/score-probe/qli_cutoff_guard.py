"""Identify QLI cutoffs that require the original layout during verification."""


def count_unsafe_score_rows(output):
    import torch

    if output.dtype != torch.int32 or output.ndim != 3 or tuple(output.shape[1:]) != (1, 576):
        raise ValueError("Expected the private mode-2 score-band output")
    band = output[..., 512:].contiguous().view(torch.float32)
    selected = band[..., 31]
    first_omitted = band[..., 32]
    gap = selected - first_omitted
    magnitude = torch.maximum(selected.abs(), first_omitted.abs())
    margin = magnitude * (4 * torch.finfo(torch.float32).eps)
    # Out-of-candidate indices receive -1e30 and can still pad a short shortlist.
    # Keep the existing dense layout when the cutoff touches that range.
    unsafe = (
        ~torch.isfinite(selected)
        | ~torch.isfinite(first_omitted)
        | (first_omitted < -1e25)
        | (gap <= margin)
    )
    return int(unsafe.sum(dtype=torch.int32).item())
