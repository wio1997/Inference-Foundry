"""Bind bounded Prefill index fusion to the qualified DeepInfer source."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

BASE_SHA = "5865bd743ebb5d388f92568ab5c87149a91f09ed904c9c56ca1421366231d6e2"

ANCHOR = """        selected = indices[start:end]
"""
END = """        pages = key.index_select(0, packed.reshape(-1).long()).view(-1, _PAGE, 1, dim)
"""
OLD_LENGTHS = """        has_keys = used.squeeze(-1) > 0
        # Empty native pages receive one safe placeholder. Their logits and
        # output are discarded before computing the per-query normalizer.
        native_lengths = used.squeeze(-1).reshape(-1).clamp_min(1)
"""


def prepare(source, destination):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError("Unexpected qualified Packed Prefill source")
    code = raw.decode()
    for snippet in (ANCHOR, END, OLD_LENGTHS):
        if code.count(snippet) != 1:
            raise ValueError("Unexpected shape of the page preparation loop")
    start = code.index(ANCHOR)
    end = code.index(END, start)
    fallback = code[start:end].replace(ANCHOR, "")
    fallback += OLD_LENGTHS
    guarded = """        selected = indices[start:end]
        if use_fused_index and selected.stride(-1) == 1:
            selected_lengths = None if lengths is None else lengths[start:end]
            packed, native_lengths, has_keys = _pack_indices(selected, selected_lengths, key.shape[0], _PAGE)
        else:
"""
    guarded += "".join("    " + line if line.strip() else line for line in fallback.splitlines(keepends=True))
    code = code[:start] + guarded + code[end:].replace(OLD_LENGTHS, "", 1)
    code = code.replace("_AUDIT_COUNT = 0\n", """_AUDIT_COUNT = 0

_PACKED_INDEX_FUSED = os.environ.get("DEEPINFER_TASK18_PACKED_INDEX_FUSED") == "1"
if _PACKED_INDEX_FUSED:
    from packed_index_fusion import pack_indices as _pack_indices
    from deepinfer.ascend_910c.extensions.native import native_eager_allowed as _native_eager_allowed
""", 1)
    code = code.replace("    metadata_for_page_count = {}\n", """    metadata_for_page_count = {}
    use_fused_index = _PACKED_INDEX_FUSED and _native_eager_allowed()
""", 1)
    compile(code, str(destination), "exec")
    with destination.open("x") as stream:
        stream.write(code)
    return {"baseline_sha256": BASE_SHA, "candidate_sha256": sha256(code.encode()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination), indent=2))
