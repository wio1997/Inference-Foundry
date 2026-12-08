"""Prepare an isolated packed Prefill probe with reusable single-block scheduling."""

import argparse
from hashlib import sha256
from pathlib import Path


PACKED_SOURCE = "d1e41aac53d3bd9e63010b151022b8728e0db0b3ba58f962a478d013c6254d51"


def prepare(source):
    data = source.read_bytes()
    if sha256(data).hexdigest() != PACKED_SOURCE:
        raise ValueError("The packed Prefill source does not match the measured rank")
    code = data.decode()
    anchor = "    for start in range(0, rows, _CHUNK_ROWS):"
    if code.count(anchor) != 1:
        raise ValueError("The packed Prefill loop is ambiguous")
    code = code.replace(anchor, "    metadata_for_page_count = {}\n" + anchor)
    original = """        meta = ops.npu_sparse_flash_mla_metadata(
            heads, 1, dim, cu_seqlens_q=index, seqused_ori_kv=native_lengths, batch_size=page_count,
            max_seqlen_q=1, max_seqlen_ori_kv=_PAGE, has_ori_kv=True, has_cmp_kv=False, **options,
        )"""
    planned = """        # The probe gives every dense page one KV block in the schedule.
        # The attention kernel still receives each page's actual length.
        meta = metadata_for_page_count.get(page_count)
        if meta is None:
            planning_lengths = torch.full_like(native_lengths, _PAGE)
            meta = ops.npu_sparse_flash_mla_metadata(
                heads, 1, dim, cu_seqlens_q=index, seqused_ori_kv=planning_lengths, batch_size=page_count,
                max_seqlen_q=1, max_seqlen_ori_kv=_PAGE, has_ori_kv=True, has_cmp_kv=False, **options,
            )
            metadata_for_page_count[page_count] = meta"""
    if code.count(original) != 1:
        raise ValueError("The original dynamic metadata call is missing")
    candidate = code.replace(original, planned)
    compile(candidate, "packed Prefill probe", "exec")
    return candidate


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    candidate = prepare(args.source)
    with args.output.open("x") as file:
        file.write(candidate)
