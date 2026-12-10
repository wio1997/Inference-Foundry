"""Bind direct KV packing to the selected 128-row DeepInfer Prefill source."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE_SHA = "b3b87be47960d141d25f649f59d5ffdc36fd85075bbe7c5d059222f61fbefb5a"
START = "        selected = indices[start:end]\n"
END = "        tiled_q = query[start:end].repeat_interleave(pages_per_row, dim=0)\n"
LENGTHS = """        has_keys = used.squeeze(-1) > 0
        # Empty native pages receive one safe placeholder. Their logits and
        # output are discarded before computing the per-query normalizer.
        native_lengths = used.squeeze(-1).reshape(-1).clamp_min(1)
"""


def render(source):
    if sha256(source).hexdigest() != BASE_SHA:
        raise ValueError("The qualified 128-row baseline changed")
    text = source.decode()
    if any(text.count(anchor) != 1 for anchor in (START, END, LENGTHS, "import torch\n")):
        raise ValueError("Unexpected Packed Prefill source layout")
    left = text.index(START)
    right = text.index(END, left)
    fallback = text[left + len(START):right] + LENGTHS
    branch = START + """        if selected.stride(-1) == 1 and key.is_contiguous():
            view = None if lengths is None else lengths[start:end]
            pages, native_lengths, has_keys = pack_pages_direct(selected, view, key, _PAGE)
        else:
""" + "".join("    " + line if line.strip() else line for line in fallback.splitlines(keepends=True))
    return (text[:left] + branch + text[right:].replace(LENGTHS, "", 1)).replace(
        "import torch\n", "import torch\n\nfrom packed_page_direct_gather import pack_pages_direct\n", 1
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    code = render(args.source.read_bytes())
    compile(code, str(args.candidate), "exec")
    with args.candidate.open("x") as output:
        output.write(code)
