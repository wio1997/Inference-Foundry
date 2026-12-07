"""Verify the private A3 mode-2 score band without changing the 512-index path."""

from hashlib import sha256
import json


def fingerprint(tensor):
    return sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def compare(rows, end, width, tied):
    import torch

    from a3_donor_bindings_g4 import make_bindings
    from probe_sglang_qli_virtual_pages import fixture, virtual_pages

    op = make_bindings()
    rng = torch.Generator().manual_seed(660291)
    candidate, table = fixture(rows, end, width)
    candidate, table = candidate.npu(), table.npu()
    device = table.device
    page_count = table.size(1)
    q = torch.randint(-32, 33, (rows, 32, 128), dtype=torch.int8, generator=rng).npu()
    key = torch.randint(-32, 33, (page_count, 128, 1, 128), dtype=torch.int8, generator=rng).npu()
    q_scale = (0.04 + torch.rand((rows, 32), generator=rng) * 0.01).half().npu()
    weight = (torch.randn((rows, 32), generator=rng) * 0.04).half().npu()
    if tied:
        weight.zero_()
    key_scale = (0.04 + torch.rand((page_count, 128, 1), generator=rng) * 0.01).half().npu()
    original_cu = torch.tensor([0, rows], dtype=torch.int32, device=device)
    original_end = torch.tensor([end], dtype=torch.int32, device=device)
    state = virtual_pages(candidate, table, end)

    def operator(picks, keys, key_scales, used_table, candidates, cu, lengths, max_q, max_k):
        metadata = op.qli_metadata(
            32, 1, 128, picks, 2, cu_seqlens_q=cu, seqused_k=lengths,
            max_seqlen_q=max_q, max_seqlen_k=max_k, batch_size=lengths.numel(),
            layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
        )
        return op.qli(
            q, keys, weight, q_scale, key_scales, picks, 2, block_table=used_table,
            metadata=metadata, candidate_mode=2, candidate_topk_index=candidates,
            candidate_topk_blocks=width, candidate_block_size=8, cu_seqlens_q=cu,
            seqused_k=lengths, max_seqlen_q=max_q, layout_q="TND",
            layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
        )[0]

    layout = {
        "original": (key, key_scale, table, candidate, original_cu, original_end, rows, end),
        "compact": (key.view(-1, 16, 1, 128), key_scale.view(-1, 16, 1), state.physical,
                    state.virtual_candidates, state.cu_query, state.used_keys, 4, state.group_capacity * 16),
    }
    report = {}
    bands = {}
    for name, args in layout.items():
        original = operator(512, *args)
        recorded = operator(576, *args)
        unchanged = torch.equal(original, recorded[..., :512])
        if not unchanged:
            raise ValueError(f"The score probe changed the first 512 indices in {name}")
        band = recorded[..., 512:].contiguous().view(torch.float32).reshape(rows, 64).cpu()
        if not torch.isfinite(band).all() or not (band[:, :-1] >= band[:, 1:]).all():
            raise ValueError(f"Invalid score-band order in {name}")
        if tied and not torch.count_nonzero(band).item() == 0:
            raise ValueError(f"Zero weight dot-products did not report zero in {name}")
        delta = band[:, 31] - band[:, 32]
        bands[name] = band
        report[name] = {
            "normal_512_indices_sha256": fingerprint(original),
            "wide_prefix_matches": unchanged,
            "band_sha256": fingerprint(band),
            "exact_cutoff_tie_rows": int((delta == 0).sum()),
            "smallest_cutoff_gap": float(delta.min()),
        }
    print(json.dumps({
        "rows": rows, "logical_key_end": end, "candidate_blocks": width, "zero_weights": tied,
        "score_band_equal_rows": int((bands["original"] == bands["compact"]).all(-1).sum()),
        "original_and_compact": report,
    }), flush=True)


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401
    from sglang.srt.hardware_backend.npu.utils import init_npu_backend

    torch.set_num_threads(1)
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expected exactly one leased logical NPU")
    torch.npu.set_device(0)
    init_npu_backend()
    with torch.inference_mode():
        compare(32, 17411, 128, True)
        compare(2048, 253952, 2048, False)
        compare(2048, 253952, 2048, True)
