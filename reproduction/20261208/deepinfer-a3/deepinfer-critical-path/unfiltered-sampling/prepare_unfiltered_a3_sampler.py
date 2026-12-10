"""Skip radix filtering launches when the caller has established both filters are off."""

import argparse
from hashlib import sha256
from pathlib import Path
from textwrap import indent


BASE = "b68bfd528f138ec4a4d17a73e04ba8e4f1234dfeb387230067365d78f42b3a39"


def prepare(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE:
        raise ValueError("A3 sampler source differs from the measured runtime")
    text = raw.decode()
    signature = "def fused_sample_tl(vocab_size, do_sample, do_reject_sampling):"
    alloc = '''        hist_p = torch.empty((rows, bins), dtype=torch.int32, device=logits.device)
        hist_k = torch.empty_like(hist_p)
'''
    start = "        _radix_init[(triton.cdiv(rows, 128),)]("
    end = "        _threshold[(rows,)]("
    if any(text.count(anchor) != 1 for anchor in (signature, alloc, start, end)):
        raise ValueError("The A3 radix launch or workspace layout changed")
    text = text.replace(signature, signature.replace("):", ", *, unfiltered=False):"), 1)
    text = text.replace(alloc, "", 1)
    left, right = text.index(start), text.index(end, text.index(start))
    # The existing threshold kernel initializes the no-filter metadata; the
    # log-softmax, random sampling and rejection kernels remain identical.
    text = text[:left] + "        if not unfiltered:\n" + indent(alloc + text[left:right], "    ") + text[right:]
    compile(text, str(output), "exec")
    with output.open("x") as stream:
        stream.write(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    prepare(**vars(parser.parse_args()))
