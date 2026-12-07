"""Reference arithmetic for changed token selections in A3 INT8 QLI."""

from math import fsum, isfinite
import struct


def fp16(number):
    return struct.unpack("<e", struct.pack("<e", number))[0]


def reference_score(query, query_scale, weights, key, key_scale):
    """Apply the producer's FP16 intermediates and a wide head reduction."""
    if len(query) != 32 or len(query_scale) != 32 or len(weights) != 32 or len(key) != 128:
        raise ValueError("Expected the measured 32-head, 128-channel QLI shape")
    products = []
    has_half_subnormal = False
    for head, scale, weight in zip(query, query_scale, weights, strict=True):
        dot = sum(q * k for q, k in zip(head, key, strict=True))
        activation = fp16(max(dot, 0) / 1024)
        coefficient = fp16(scale * weight)
        has_half_subnormal |= any(0 < abs(term) < 2 ** -14 for term in (activation, coefficient))
        products.append(activation * coefficient)
    score = fsum(products) * key_scale
    if not isfinite(score):
        raise ValueError("Non-finite reference score")
    return score, has_half_subnormal


def compare_selections(query, q_scale, weights, keys, key_scales, missing_count):
    if not 0 < missing_count < len(keys):
        raise ValueError("Expected tokens selected exclusively by each layout")
    scores = [reference_score(query, q_scale, weights, key, scale)
              for key, scale in zip(keys, key_scales, strict=True)]
    missing = [value for value, _ in scores[:missing_count]]
    added = [value for value, _ in scores[missing_count:]]
    return {
        "scope": "Source-equivalent FP16 operands with FP64 head accumulation. Native scores are unavailable on A3.",
        "selected_only_by_original": len(missing),
        "selected_only_by_virtual": len(added),
        "original_only_reference_score_range": [min(missing), max(missing)],
        "virtual_only_reference_score_range": [min(added), max(added)],
        "ranges_overlap": max(min(missing), min(added)) <= min(max(missing), max(added)),
        "original_min_minus_virtual_max": min(missing) - max(added),
        "half_subnormal_operand_seen": any(subnormal for _, subnormal in scores),
    }


def audit_changed_row(q, q_scale, weights, key, key_scale, table, original, compact, candidates, visible_end):
    """Read only the differing valid C1 keys from the original cache."""
    baseline, virtual = [set(value for value in row if value >= 0) for row in (original, compact)]
    missing = sorted(baseline - virtual)
    added = sorted(virtual - baseline)
    indices = missing + added
    allowed = {candidate for candidate in candidates if candidate >= 0}
    if not missing or not added or len(indices) > 32 or any(
        value >= visible_end or value // 8 not in allowed for value in indices
    ):
        return {"scope": "Score audit skipped outside bounded visible candidate replacements."}

    import torch

    selected = torch.tensor(indices, device=table.device, dtype=torch.long)
    page = selected.div(128, rounding_mode="floor")
    slot = selected.remainder(128)
    physical = table.flatten()[page].long()
    return compare_selections(
        q.cpu().tolist(), q_scale.cpu().tolist(), weights.cpu().tolist(),
        key[physical, slot, 0].cpu().tolist(), key_scale[physical, slot, 0, 0].cpu().tolist(),
        len(missing),
    )
