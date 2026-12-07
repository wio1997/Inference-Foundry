"""Check the installed INT8 index logits and ragged top-k on repeatable C550 inputs."""

from hashlib import sha256
import json
import os

import torch

from sglang.kernels.ops.attention.dsv4 import topk_transform_ragged_v2
from sglang.kernels.ops.attention.dsv4.index_logits import flat_index_logits_tiles


def digest(rows):
    return sha256(rows.contiguous().cpu().numpy().tobytes()).hexdigest()


def check_selection(scores, lengths, offsets, repeat=8, selector=topk_transform_ragged_v2):
    valid = torch.arange(scores.shape[1], device=scores.device)[None, :] < lengths[:, None]
    values = scores.masked_fill(~valid, -torch.inf)
    expected = values.topk(512, sorted=True).values
    expected.masked_fill_(torch.arange(512, device=scores.device)[None, :] >= lengths[:, None], -torch.inf)
    set_digests, order_digests = set(), set()
    invalid_rows = 0
    for _ in range(repeat):
        output = offsets.new_full((scores.shape[0], 512), -999)
        selector(scores.clone(), lengths, out_offsets=offsets, out_indices=output)
        selected = torch.where(output < 0, output, output - offsets[:, None]).to(torch.int64)
        ordered = selected.sort(dim=-1).values
        duplicate = ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any(dim=-1)
        bounds = ((selected == -1) | ((selected >= 0) & (selected < lengths[:, None]))).all(dim=-1)
        chosen = values.gather(1, selected.clamp(0, scores.shape[1] - 1))
        chosen.masked_fill_(selected < 0, -torch.inf)
        equivalent = (chosen.sort(dim=-1, descending=True).values == expected).all(dim=-1)
        invalid_rows += int((duplicate | ~bounds | ~equivalent).sum().item())
        set_digests.add(digest(ordered))
        order_digests.add(digest(selected))
    return {
        "invalid_row_repetitions": invalid_rows,
        "sets_observed": len(set_digests),
        "orders_observed": len(order_digests),
        "repetitions": repeat,
    }


def check_index(width, rows, cp_rank):
    device = torch.device("cuda:0")
    generator = torch.Generator().manual_seed(87287 + width + cp_rank)
    q_host = torch.randint(-15, 16, (rows, 32, 128), generator=generator, dtype=torch.int8)
    k_host = torch.randint(-15, 16, (width, 128), generator=generator, dtype=torch.int8)
    scale_host = torch.randint(2, 9, (width,), generator=generator).float() / 64
    weights_host = torch.randint(-64, 65, (rows, 32), generator=generator).float() / 128
    q = q_host.to(device)
    kv = (k_host.to(device), scale_host.to(device))
    weights = weights_host.to(device)
    positions = (torch.arange(rows, dtype=torch.int32) * 8 + cp_rank + 1).clamp_max(width)
    if (rows - 1) * 8 < width - 8:
        # Bounded late chunk at a large context length.
        positions = (positions + width - rows * 8).clamp_max(width)
    lengths = positions.to(device)
    starts = torch.zeros_like(lengths)
    result_scores = None
    score_digests = set()
    for _ in range(8):
        tiles = list(flat_index_logits_tiles(q=q, kv=kv, weights=weights, starts=starts, lengths=lengths,
                                            context_lengths=[width], budget_bytes=1 << 30))
        if len(tiles) != 1:
            raise RuntimeError(f"Expected one score tile, received {len(tiles)}")
        _, scores = tiles[0]
        mask = torch.arange(scores.shape[1], device=device)[None, :] < lengths[:, None]
        score_digests.add(digest(scores.masked_fill(~mask, 0.0)))
        result_scores = scores
    largest_error = 0.0
    for row in (rows // 2, rows - 1):
        limit = int(positions[row])
        dots = q_host[row].float() @ k_host[:limit].T.float()
        reference = (dots.clamp_min(0) * weights_host[row, :, None]).sum(0) * scale_host[:limit]
        tested = result_scores[row, :limit].cpu()
        largest_error = max(largest_error, float((reference - tested).abs().max()))
    # Distinct scores detect membership errors. Repeated scores test tie selection,
    # where several sets can be mathematically valid but still affect later attention.
    columns = torch.arange(result_scores.shape[1], device=device)
    synthetic = columns[None, :].expand(rows, -1)
    permuted = (synthetic * (2 * result_scores.shape[1] - 1)) % result_scores.shape[1]
    unique = torch.where(mask, permuted, 1 << 24).float()
    ties = torch.where(mask, permuted % 4, 1 << 24).float()
    offsets = starts + 12
    result = {
        "width": width, "rows": rows, "cp_rank_shape": cp_rank,
        "valid_score_bitpatterns": len(score_digests),
        "sampled_reference_max_abs_error": largest_error,
        "index_scores_topk": check_selection(result_scores, lengths, offsets),
        "unique_score_topk": check_selection(unique, lengths, offsets),
        "tied_score_topk": check_selection(ties, lengths, offsets),
    }
    if "canonical_ragged_topk" in globals():
        result["canonical_index_scores_topk"] = check_selection(
            result_scores, lengths, offsets, selector=canonical_ragged_topk)
        result["canonical_unique_score_topk"] = check_selection(
            unique, lengths, offsets, selector=canonical_ragged_topk)
        result["canonical_tied_score_topk"] = check_selection(
            ties, lengths, offsets, selector=canonical_ragged_topk)
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    torch.set_num_threads(2)
    if os.environ.get("SGLANG_DSV4_INDEX_CACHE_TYPE") != "int8" or torch.cuda.device_count() != 1:
        raise RuntimeError("The probe requires exactly one exposed GPU and the production INT8 index cache")
    free, _ = torch.cuda.mem_get_info()
    if free < 256 * 1024**2:
        raise RuntimeError(f"Insufficient free device memory for the probe: {free}")
    print(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__, "free_bytes": free}))
    for width, rows, cp_rank in ((512, 64, 7), (513, 65, 0), (1024, 128, 7), (1025, 129, 0), (32768, 32, 7)):
        check_index(width, rows, cp_rank)


if __name__ == "__main__":
    main()
