"""Apply a calibrated same-DP replica assignment to one fully active Prefill shape."""

from functools import lru_cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from time import time_ns

import torch
import triton
import triton.language as tl


_warmed = set()
_observed = {}


@triton.jit
def _redistribute(ids, active, source: tl.constexpr, first: tl.constexpr, second: tl.constexpr,
                  first_bp: tl.constexpr, both_bp: tl.constexpr, elements: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    inside = offset < elements
    value = tl.load(ids + offset, mask=inside, other=-1)
    row_valid = tl.load(active + offset // 6, mask=inside, other=0)
    eligible = (value == source) & row_valid & inside
    indicator = eligible.to(tl.int32)
    position = tl.cumsum(indicator, axis=0)
    count = tl.sum(indicator, axis=0)
    first_cut = count * first_bp // 10000
    last_cut = count * both_bp // 10000
    target = tl.where(position <= first_cut, first, second)
    result = tl.where(eligible & (position <= last_cut), target, value)
    tl.store(ids + offset, result, mask=inside)


@lru_cache(maxsize=1)
def _policy(path):
    launcher = json.loads(Path(os.environ["SGLANG_G95_MAPPING_AUDIT_PLAN"]).read_bytes())
    mapping = Path(launcher["mapping_path"]).read_bytes()
    payload = json.loads(Path(path).read_bytes())
    actual = sha256(mapping).hexdigest()
    if actual != payload["placement_sha256"] or launcher["mapping_sha256"] != actual:
        raise ValueError("Replica policy does not match the active expert placement")
    layers = json.loads(mapping)["physical_to_logical_map"]
    choices = {}
    for row in payload["rules"]:
        layer, source, first, second = (row[k] for k in ("layer", "source_slot", "first_slot", "second_slot"))
        if (type(layer) is not int or not 0 <= layer < 20 or layer in choices or any(
                type(slot) is not int or not 0 <= slot < 400 for slot in (source, first, second))):
            raise ValueError("Invalid replica policy layer or slots")
        if (len({slot // 25 for slot in (source, first, second)}) != 3 or
                len({slot // 100 for slot in (source, first, second)}) != 1 or
                len({layers[layer][slot] for slot in (source, first, second)}) != 1):
            raise ValueError("Replica rule must preserve a logical expert within the same owner DP")
        ratios = row["source_rank_basis_points"]
        if len(ratios) != 16 or any(len(pair) != 2 or any(type(x) is not int for x in pair)
                                    or not 0 <= pair[0] <= pair[1] <= 10000 for pair in ratios):
            raise ValueError("Replica rule has invalid per-sender fractions")
        choices[layer] = source, first, second, ratios
    return choices


def remap_inplace(ids, active, layer, dp_tokens, rank):
    path = os.environ.get("SGLANG_TASK18_SAME_DP_REPLICA_POLICY")
    if not path or tuple(dp_tokens or ()) != (8192, 8192, 8192, 8192):
        return
    rule = _policy(path).get(layer)
    if rule is None:
        return
    if (ids.shape != (2048, 6) or ids.dtype != torch.int32 or ids.device.type != "npu"
            or not ids.is_contiguous() or active.shape != (2048,) or active.dtype != torch.bool
            or not active.is_contiguous() or active.device != ids.device or not 0 <= rank < 16):
        raise ValueError("Unexpected selected replica remap payload")
    source, first, second, fractions = rule
    first_bp, both_bp = fractions[rank]
    if both_bp > 0:
        _launch(ids, active, source, first, second, first_bp, both_bp)
        key = layer, rank
        hit = _observed.get(key, 0) + 1
        _observed[key] = hit
        if hit == 1 or hit % 4 == 0:
            logging.getLogger(__name__).info("TASK18_SAME_DP_REPLICA_HIT rank=%d layer=%d hit=%d wall_ns=%d",
                                             rank, layer, hit, time_ns())


def _launch(ids, active, source, first, second, first_bp, both_bp):
    block = 1024
    _redistribute[(triton.cdiv(ids.numel(), block),)](
        ids, active, source, first, second, first_bp, both_bp, ids.numel(), block,
    )


def warm_once(device, layer, rank):
    path = os.environ.get("SGLANG_TASK18_SAME_DP_REPLICA_POLICY")
    if not path or (layer, rank) in _warmed:
        return
    rule = _policy(path).get(layer)
    if rule is None:
        return
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph

    if get_is_capture_mode() or is_in_breakable_cuda_graph():
        return
    source, first, second, fractions = rule
    first_bp, both_bp = fractions[rank]
    if both_bp:
        ids = torch.full((2048, 6), source, dtype=torch.int32, device=device)
        active = torch.ones((2048,), dtype=torch.bool, device=device)
        active[0] = False
        untouched = (source + 1) % 400
        ids[-1, -1] = untouched
        _launch(ids, active, source, first, second, first_bp, both_bp)
        actual = ids.cpu().flatten().tolist()
        expected = [source] * (2048 * 6)
        expected[-1] = untouched
        for begin in range(0, len(expected), 1024):
            eligible = [i for i in range(max(6, begin), min(begin + 1024, len(expected) - 1))]
            cut = len(eligible) * first_bp // 10000
            end = len(eligible) * both_bp // 10000
            for i in eligible[:cut]:
                expected[i] = first
            for i in eligible[cut:end]:
                expected[i] = second
        if actual != expected:
            raise RuntimeError("Same-DP replica kernel did not match the synthetic non-active-row check")
    _warmed.add((layer, rank))
