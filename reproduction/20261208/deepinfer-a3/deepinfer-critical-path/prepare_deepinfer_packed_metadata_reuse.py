"""Share invariant plans across eager Packed Prefill calls on the same stream."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


BASE_SHA = '5865bd743ebb5d388f92568ab5c87149a91f09ed904c9c56ca1421366231d6e2'
CACHE = '''
_REUSE_PLANS = os.environ.get("DEEPINFER_TASK18_REUSE_PACKED_MLA_PLAN") == "1"
_PLAN_LOCAL = threading.local()
_MAX_PLANS = 16


def _shared_prefill_plans(query):
    if not _REUSE_PLANS:
        return None
    from deepinfer.ascend_910c.extensions.native import native_eager_allowed

    if not native_eager_allowed():
        return None
    stream = torch.npu.current_stream(query.device)
    key = (query.device, stream.npu_stream)
    cached = getattr(_PLAN_LOCAL, "entry", None)
    if cached is None or cached[0] != key:
        # Retain the stream wrapper and do not carry device plans across streams.
        cached = (key, stream, {})
        _PLAN_LOCAL.entry = cached
    return cached[2]

'''


def prepare(source, target):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError('Unexpected Packed Prefill source')
    text = raw.decode()
    pairs = (
        ('import os\n', 'import os\nimport threading\n'),
        ('\ndef packed_dense_attention(', CACHE + '\ndef packed_dense_attention('),
        ('    metadata_for_page_count = {}\n',
         '    metadata_for_page_count = {}\n    reusable_plans = _shared_prefill_plans(query)\n'),
        ('''        index = torch.arange(page_count + 1, dtype=torch.int32, device=query.device)
        table = index[:page_count].view(-1, 1)''',
         '''        plan_key = (page_count, heads, dim)
        shared_plan = reusable_plans.get(plan_key) if reusable_plans is not None else None
        if shared_plan is None:
            index = torch.arange(page_count + 1, dtype=torch.int32, device=query.device)
            table = index[:page_count].view(-1, 1)
        else:
            index, table, _ = shared_plan'''),
        ('        meta = metadata_for_page_count.get(page_count)\n',
         '        meta = shared_plan[2] if shared_plan is not None else metadata_for_page_count.get(page_count)\n'),
        ('            metadata_for_page_count[page_count] = meta\n',
         '''            metadata_for_page_count[page_count] = meta
        if reusable_plans is not None and shared_plan is None:
            if len(reusable_plans) == _MAX_PLANS:
                reusable_plans.pop(next(iter(reusable_plans)))
            reusable_plans[plan_key] = (index, table, meta)
'''),
    )
    for before, after in pairs:
        if text.count(before) != 1:
            raise ValueError(f'Unexpected Packed Prefill anchor: {before}')
        text = text.replace(before, after, 1)
    compile(text, str(target), 'exec')
    with target.open('x') as stream:
        stream.write(text)
    return {'baseline_sha256': BASE_SHA, 'candidate_sha256': sha256(text.encode()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.target), indent=2))
