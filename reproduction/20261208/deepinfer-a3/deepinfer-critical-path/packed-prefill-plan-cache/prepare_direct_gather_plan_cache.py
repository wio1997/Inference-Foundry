"""Reuse immutable Packed Prefill plans on the producing NPU stream."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE = "544e8e006378882a99d25db6458349cbd6947c68fe9eea11e8e441a4efa758bd"
CACHE = '''
_PLAN_LOCAL = threading.local()
_MAX_PREFILL_PLANS = 16


def _shared_plans(query):
    from deepinfer.ascend_910c.extensions.native import native_eager_allowed

    if not native_eager_allowed():
        return {}
    stream = torch.npu.current_stream(query.device)
    key = (query.device, stream.npu_stream)
    entry = getattr(_PLAN_LOCAL, "entry", None)
    if entry is None or entry[0] != key:
        entry = (key, stream, {})
        _PLAN_LOCAL.entry = entry
    return entry[2]


def _remember_plan(plans, key, value):
    if len(plans) >= _MAX_PREFILL_PLANS:
        del plans[next(iter(plans))]
    plans[key] = value

'''
SETUP = '''    no_sink = torch.full((heads,), -1e30, dtype=torch.float32, device=query.device)
    offsets = torch.arange(topk, dtype=torch.int32, device=query.device)
    page_offsets = torch.arange(_PAGE, dtype=torch.int32, device=query.device)
'''
PAGE_INDEX = '''    metadata_for_page_count = {}
    page_capacity = min(rows, _CHUNK_ROWS) * pages_per_row
    page_index = torch.arange(page_capacity + 1, dtype=torch.int32, device=query.device)
    page_table = page_index[:-1].view(-1, 1)
'''
PLAN = '''        index = page_index[:page_count + 1]
        table = page_table[:page_count]
        # The probe gives every dense page one KV block in the schedule.
        # The attention kernel still receives each page's actual length.
        meta = metadata_for_page_count.get(page_count)
        if meta is None:
            planning_lengths = torch.full_like(native_lengths, _PAGE)
            meta = ops.npu_sparse_flash_mla_metadata(
                heads, 1, dim, cu_seqlens_q=index, seqused_ori_kv=planning_lengths, batch_size=page_count,
                max_seqlen_q=1, max_seqlen_ori_kv=_PAGE, has_ori_kv=True, has_cmp_kv=False, **options,
            )
            metadata_for_page_count[page_count] = meta
'''


def render(raw):
    if sha256(raw).hexdigest() != BASE:
        raise ValueError("The qualified direct-gather control changed")
    text = raw.decode()
    changes = (
        ("import os\n", "import os\nimport threading\n"),
        ("\ndef packed_dense_attention(", CACHE + "\ndef packed_dense_attention("),
        (SETUP, '''    reusable = _shared_plans(query)
    sink_key = ("empty_sink", heads)
    no_sink = reusable.get(sink_key)
    if no_sink is None:
        no_sink = torch.full((heads,), -1e30, dtype=torch.float32, device=query.device)
        _remember_plan(reusable, sink_key, no_sink)
    offsets = page_offsets = None
'''),
        (PAGE_INDEX, ""),
        ('''        else:
            valid = (selected >= 0) & (selected < key.shape[0])
''', '''        else:
            if offsets is None:
                offsets = torch.arange(topk, dtype=torch.int32, device=query.device)
                page_offsets = torch.arange(_PAGE, dtype=torch.int32, device=query.device)
            valid = (selected >= 0) & (selected < key.shape[0])
'''),
        (PLAN, '''        plan_key = ("packed_mla", page_count, heads, dim)
        plan = reusable.get(plan_key)
        if plan is None:
            index = torch.arange(page_count + 1, dtype=torch.int32, device=query.device)
            table = index[:-1].view(-1, 1)
            # Plan for one block per dense page. The kernel still uses the real lengths.
            planning_lengths = torch.full_like(native_lengths, _PAGE)
            meta = ops.npu_sparse_flash_mla_metadata(
                heads, 1, dim, cu_seqlens_q=index, seqused_ori_kv=planning_lengths, batch_size=page_count,
                max_seqlen_q=1, max_seqlen_ori_kv=_PAGE, has_ori_kv=True, has_cmp_kv=False, **options,
            )
            plan = index, table, meta
            _remember_plan(reusable, plan_key, plan)
        index, table, meta = plan
'''),
    )
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Unexpected Packed Prefill anchor: {before[:65]}")
        text = text.replace(before, after, 1)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = render(args.source.read_bytes())
    compile(text, str(args.output), "exec")
    with args.output.open("x") as stream:
        stream.write(text)
