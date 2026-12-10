"""Bind the prefix counter only to the selected chronological mode-3 finalizer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


WRAPPER = "a9d10fa74597c99cc48ea4491af5d3d3307cad09b49d4e960cc30d33b6dc9940"
FINALIZER = "04325a116a56955baa22e298e9393b292aec95137708a206c230ece269ea6389"
BACKEND = "CONTIGUOUS_CHRONOLOGICAL_PREFIX"
SWITCH = "SGLANG_QLI_MODE3_PREFIX_LENGTHS"
REDUCTION = "        torch.sum(full>=0,dim=-1,keepdim=True,dtype=torch.int32,out=lengths_output)\n"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def emit(wrapper, finalizer):
    assert (digest(wrapper), digest(finalizer)) == (WRAPPER, FINALIZER)
    source = wrapper.read_text()
    assert source.count("import torch\n") == source.count(REDUCTION) == 1
    source = source.replace("import torch\n", "import os\n\nimport torch\n", 1)
    source = source.replace(
        REDUCTION,
        f"""        if (
            mode == 3 and os.environ.get("{SWITCH}") == "1"
            and getattr(finalize_indices, "__module__", None) == "prepare_indexer_indices"
            and getattr(finalize_indices, "__name__", None) == "prepare_indexer_indices"
        ):
            from qli_prefix_lengths import write_prefix_lengths

            if write_prefix_lengths(full, lengths_output):
                return full, None
""" + REDUCTION,
        1,
    )
    compile(source, str(wrapper), "exec")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wrapper", "finalizer", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    code = emit(args.wrapper, args.finalizer)
    args.output.write_text(code)
    print(json.dumps({
        "scope": "Guarded mode-3 finalized lengths, preserving all-gather and chronological indices.",
        "index_layout": BACKEND, "switch": SWITCH, "wrapper_sha256": digest(args.output),
        "reference_wrapper_sha256": WRAPPER, "reference_finalizer_sha256": FINALIZER,
    }, indent=2))
