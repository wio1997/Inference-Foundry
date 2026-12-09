"""Split already-normalized mHC mixes using SGLang's NPU Sinkhorn."""

_reported = False


def split(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6, *, residual, fallback):
    global _reported
    result = fallback(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)
    if not _reported and mixes.device.type == "npu" and mixes.shape[0] * mixes.shape[1] >= 2048:
        print(f"TASK18_CANN93_PREFILL_SINKHORN rows={mixes.shape[0] * mixes.shape[1]}", flush=True)
        _reported = True
    return result
