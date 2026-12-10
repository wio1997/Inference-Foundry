"""Create a selectable overlay against the exact SGLang dispatch source."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


PIN = "19ff435b1ede3a336336c611a444e9767388c96a16093deded4a627bed69c027"
ANCHOR = """    topk_ids = topk_ids.flatten()

    num_valid = info.partial_logical_to_all_physical_map_num_valid[topk_ids]
"""
INSERTION = """    topk_ids = topk_ids.flatten()

    if (
        os.getenv("SGLANG_TASK18_FUSED_EPLB") == "1"
        and not info.rank_invariant
        and device.type == "npu"
        and info.num_physical_experts == 400
        and len(topk_ids_original_shape) == 2
        and topk_ids_original_shape[-1] == 6
        and original_dtype in (torch.int32, torch.int64)
    ):
        counts = info.partial_logical_to_all_physical_map_num_valid
        slots = info.partial_logical_to_all_physical_map
        if counts.shape == (384,) and slots.ndim == 2 and slots.shape[0] == 384 \\
                and counts.is_contiguous() and slots.is_contiguous():
            from fuseep_eplb_remap import remap

            draws = torch.randint(0, 65536, topk_ids.shape, dtype=torch.int32, device=device)
            return remap(topk_ids, draws, counts, slots).view(topk_ids_original_shape)

    num_valid = info.partial_logical_to_all_physical_map_num_valid[topk_ids]
"""


def bind(raw):
    assert sha256(raw).hexdigest() == PIN
    text = raw.decode()
    assert text.count(ANCHOR) == 1 and text.count("from dataclasses import dataclass\n") == 1
    text = text.replace("from dataclasses import dataclass\n", "from dataclasses import dataclass\nimport os\n", 1)
    result = text.replace(ANCHOR, INSERTION, 1)
    compile(result, "expert_location_dispatch.py", "exec")
    return result.encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = bind(args.source.read_bytes())
    args.output.write_bytes(output)
    print(json.dumps({"source_sha256": PIN, "candidate_sha256": sha256(output).hexdigest(),
                      "scope": "Selectable NPU EPLB overlay. A single existing Torch RNG draw is consumed."}, indent=2))
