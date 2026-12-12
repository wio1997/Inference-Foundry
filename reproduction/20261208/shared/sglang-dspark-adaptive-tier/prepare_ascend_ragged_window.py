"""Render a scalar-row ragged verify window for the pinned Ascend compiler."""

import argparse
from hashlib import sha256
from pathlib import Path


NATIVE_SHA = "b58cd173d85d5e992dc442913eeba5f4e1d12ca5214bb1937992e935f374a282"
NATIVE_PATH = "/sgl-workspace/sglang/python/sglang/kernels/ops/speculative/dspark/dspark_verify_window.py"


def render(source):
    if sha256(source).hexdigest() != NATIVE_SHA:
        raise ValueError("Unexpected native ragged-window source")
    text = source.decode()
    start = text.index("@triton.jit(\n    do_not_specialize=")
    body = text.index("    offs = tl.program_id(0) * BLOCK_T", start)
    end = text.index("def build_ragged_verify_window_triton(\n", body)
    head = text[start:body].replace("_ragged_verify_window_kernel", "_ascend_ragged_verify_window_kernel")
    # This path scans request lengths as scalars and keeps all selection in
    # one-dimensional integer lanes. Padded KV reads use a valid row offset.
    head = head.replace("    BLOCK_BS: tl.constexpr,\n", "")
    ascend = '''    offs = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = offs < n
    req = tl.zeros([BLOCK_T], dtype=tl.int32)
    start = tl.zeros([BLOCK_T], dtype=tl.int32)
    total = 0
    for row in range(num_rows):
        count = tl.load(verify_lens_ptr + row).to(tl.int32)
        total += count
        before = (offs >= total).to(tl.int32)
        req += before
        start += count * before
    valid = mask.to(tl.int32) * (offs < total).to(tl.int32)
    safe_req = tl.minimum(req, bs - 1)
    within = (offs - start) * valid
    prefix = tl.load(prefix_lens_ptr + safe_req, mask=mask, other=0).to(tl.int64)
    pool = tl.load(req_pool_indices_ptr + safe_req, mask=mask, other=0).to(tl.int64)
    position = prefix * valid + within
    cache = tl.load(req_to_token_ptr + pool * req_to_token_stride + position, mask=mask, other=0).to(tl.int64)
    anchor = tl.load(draft_block_ids_ptr + safe_req.to(tl.int64) * draft_block_ids_stride,
                     mask=mask, other=0).to(tl.int64)
    draft = tl.load(draft_tokens_ptr + safe_req.to(tl.int64) * draft_tokens_stride + tl.maximum(within - 1, 0),
                    mask=mask, other=0).to(tl.int64)
    use_anchor = (within == 0).to(tl.int64)
    token = anchor * use_anchor + draft * (1 - use_anchor)
    tl.store(positions_ptr + offs, position, mask=mask)
    tl.store(cache_loc_ptr + offs, cache * valid, mask=mask)
    tl.store(verify_ids_ptr + offs, token * valid, mask=mask)
    tl.store(window_index_ptr + offs, (safe_req.to(tl.int64) * width + within + 1) * valid - 1, mask=mask)


'''
    text = text[:end] + head + ascend + text[end:]
    launch = "    _ragged_verify_window_kernel[(triton.cdiv(padded_total, 32),)](\n"
    assert text.count(launch) == 1
    select = '''    kernel = _ascend_ragged_verify_window_kernel if _is_npu else _ragged_verify_window_kernel
    tile = {} if _is_npu else {"BLOCK_BS": 256}
    kernel[(triton.cdiv(padded_total, 32),)](
'''
    text = text.replace(launch, select, 1).replace("        BLOCK_BS=256,\n", "        **tile,\n", 1)
    compile(text, NATIVE_PATH, "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expected = render(args.source.read_bytes())
    args.output.write_text(expected)
    print(sha256(expected.encode()).hexdigest())
