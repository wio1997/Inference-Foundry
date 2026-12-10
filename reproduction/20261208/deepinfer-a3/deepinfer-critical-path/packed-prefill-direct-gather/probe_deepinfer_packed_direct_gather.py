"""Compare original and direct packing through the complete native attention path."""

from hashlib import sha256
import json
from pathlib import Path

import torch
import torch_npu

from packed_page_direct_gather import pack_pages_direct
from probe_deepinfer_packed_prefill_fused_merge import inputs, load, time_arms


def verify_pages(query, lookup, selected, scale, sink, lengths):
    del query, scale, sink
    selected = selected[:9]
    if lengths is not None:
        lengths = lengths[:9]
    shape = (selected.shape[0], 5, 128)
    valid = (selected >= 0) & (selected < lookup.shape[0])
    if lengths is not None:
        valid &= torch.arange(640, device=selected.device)[None, :] < lengths[:, None]
    chosen = selected.reshape(shape)
    valid = valid.reshape(shape)
    prefix = valid.cumsum(-1, dtype=torch.int32)
    used = prefix[..., -1:]
    offsets = torch.arange(128, device=selected.device)
    positions = torch.where(valid, prefix - 1, used + offsets - prefix)
    packed = torch.zeros_like(chosen).scatter_(
        -1, positions.long(), chosen.masked_fill(~valid, 0)
    )
    expected = lookup.index_select(0, packed.flatten().long())
    pages, native_lengths, has_keys = pack_pages_direct(selected, lengths, lookup)
    assert torch.equal(pages.view(-1, 1, 512), expected)
    assert torch.equal(native_lengths, used.flatten().clamp_min(1))
    assert torch.equal(has_keys, used.squeeze(-1) > 0)


@torch.inference_mode()
def main():
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    torch.set_num_threads(1)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    old, new = load("original"), load("candidate")
    for rows in (515, 2048):
        args = inputs(rows, torch.device("npu", 0))
        without_sink = (*args[:4], None, None)
        for case in (args, without_sink):
            verify_pages(*case)
            expected = old.prefill_packed_if_supported(*case)
            actual = new.prefill_packed_if_supported(*case)
            assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
        operations = [lambda module=module: module.prefill_packed_if_supported(*args)
                      for module in (old, new)]
        data = {"rows": rows, "exact_pages": True, "bitwise_output_and_lse": True,
                "candidate_sha256": sha256(Path("candidate.py").read_bytes()).hexdigest(),
                **time_arms(operations)}
        print(json.dumps(data), flush=True)


if __name__ == "__main__":
    main()
