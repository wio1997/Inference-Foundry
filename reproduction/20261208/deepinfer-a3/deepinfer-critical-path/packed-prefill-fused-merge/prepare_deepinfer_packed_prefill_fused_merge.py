"""Retain the native 128-key pages while merging their BF16 outputs in one kernel."""

import argparse
from hashlib import sha256
from pathlib import Path

PREFILL_SHA = "5865bd743ebb5d388f92568ab5c87149a91f09ed904c9c56ca1421366231d6e2"

KERNEL = '''

@triton.jit
def _merge_packed_pages(values, stats, real_page, sink, output, lse,
                        heads: tl.constexpr, dim: tl.constexpr, pages: tl.constexpr,
                        page_tile: tl.constexpr, head_tile: tl.constexpr, with_sink: tl.constexpr):
    row = tl.program_id(0)
    h = tl.program_id(1) * head_tile + tl.arange(0, head_tile)
    feat = tl.arange(0, dim)
    p = tl.arange(0, page_tile)
    page = row * pages + p
    valid = tl.load(real_page + page, p < pages, other=0) != 0
    scores = tl.load(stats + page[:, None] * heads + h[None, :],
                     valid[:, None], other=-float("inf")).to(tl.float32)
    nonempty = tl.sum(valid.to(tl.int32), axis=0) > 0
    max_page = tl.max(scores, axis=0)
    stable_max = tl.where(nonempty, max_page, 0.0)
    page_lse = stable_max + tl.log(tl.sum(tl.exp(scores - stable_max[None, :]), axis=0))
    if with_sink:
        sink_value = tl.load(sink + h).to(tl.float32)
        top = tl.maximum(tl.where(nonempty, page_lse, 0.0), sink_value)
        norm = top + tl.log(tl.exp(page_lse - top) + tl.exp(sink_value - top))
    else:
        norm = page_lse
    norm = tl.where(nonempty, norm, 0.0)
    out = tl.full((head_tile, dim), 0, tl.float32)
    for i in tl.static_range(0, pages):
        slot = row * pages + i
        present = tl.load(real_page + slot) != 0
        score = tl.load(stats + slot * heads + h, present, other=-float("inf")).to(tl.float32)
        weight = tl.exp(score - norm)
        base = (slot * heads + h) * dim
        v = tl.load(values + base[:, None] + feat[None, :], present, other=0).to(tl.float32)
        out += v * weight[:, None]
    tl.store(output + ((row * heads + h) * dim)[:, None] + feat[None, :], out)
    tl.store(lse + row * heads + h, tl.where(nonempty, page_lse, float("inf")))

'''

MERGE_SITE = "        stats = stats.reshape(active, pages_per_row, heads).float()\n"


def transform(text):
    if text.count(MERGE_SITE)!=1 or text.count("import torch\n")!=1:
        raise ValueError("Packed attention source has a different merge or import site")
    text=text.replace("import torch\n","import torch\nimport triton\nimport triton.language as tl\n",1)
    text=text.replace("\n\ndef packed_dense_attention",KERNEL+"\ndef packed_dense_attention",1)
    return text.replace(MERGE_SITE,'''        if result.is_contiguous() and (sink is None or sink.is_contiguous()):
            _merge_packed_pages[(active, heads // 4)](
                output.contiguous(), stats.contiguous(), has_keys.contiguous(),
                stats if sink is None else sink, result[start:end], lse[start:end],
                heads, dim, pages_per_row, triton.next_power_of_2(pages_per_row),
                4, sink is not None,
            )
            continue
'''+MERGE_SITE,1)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original",type=Path)
    cli.add_argument("candidate",type=Path)
    a=cli.parse_args()
    raw=a.original.read_bytes()
    if sha256(raw).hexdigest()!=PREFILL_SHA:
        raise ValueError("The prototype requires the recorded active Packed Prefill source")
    candidate=transform(raw.decode())
    compile(candidate,str(a.candidate),"exec")
    a.candidate.write_text(candidate)
