"""Add exact owner counts to the selected CANN 9.2.0 FuseEP Prefill route."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

MEASURED_WRAPPERS = {
    "006ef9979dcd9a8c3c971ee1f339ff68abed5312fe397303a2b960c213af0769",
    "c9878561432789c6d0bfc5e21b8720a0a7c3d27715cfe5f1424d42ec5661951e",
}
ANCHOR = "_G95_CAPTURE_DIR=os.environ.get('SGLANG_G95_ROUTE_CAPTURE_DIR','')\n"
FUNCTION = "def exact_received_capacity(ids, active, group, total_experts, global_limit, layer_id=None, global_tokens=None):\n"
LEGACY = """    if total_experts % group.size() or ids.ndim != 2 or active.shape != ids.shape[:1]:
        raise ValueError('Invalid expert owner/count geometry')
    hist = torch.zeros(total_experts, dtype=torch.int32, device=ids.device)
"""
GUARD = """_USE_OWNER_COUNTS = os.environ.get("SGLANG_NPU_FUSEEP_OWNER_COUNTS") == "1"
if _USE_OWNER_COUNTS and _G95_CAPTURE_DIR and (Path(_G95_CAPTURE_DIR) / "ARMED").is_file():
    raise ValueError("Owner counts do not produce the per-expert diagnostic histogram")
"""
HELPER = '''def _exact_owner_capacity(ids, active, group, global_limit, dist):
    """All-reduce exact owner totals with one extra bin for invalid IDs."""
    from fuseep_owner_counts import owner_counts

    # Keep one collective shape on all EP ranks even for empty source batches.
    counts = owner_counts(ids.contiguous(), active.contiguous())
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=histogram_group(group))
    invalid = counts[-1]
    maximum = counts[:-1].max()
    # Transfer one scalar, just like the 400-bin path.
    received = int(torch.where(invalid > 0, -invalid, maximum).item())
    if received < 0:
        raise ValueError(f"Encountered {-received} invalid active expert routes")
    capacity = max(1, received)
    if capacity > global_limit:
        raise ValueError(f"Actual incoming routes {capacity} exceed configured ceiling {global_limit}")
    return capacity


'''
REPLACEMENT = """    if total_experts % group.size() or ids.ndim != 2 or active.shape != ids.shape[:1]:
        raise ValueError('Invalid expert owner/count geometry')
    if _USE_OWNER_COUNTS and total_experts == 400 and group.size() == 16:
        return _exact_owner_capacity(ids, active, group, global_limit, dist)
    hist = torch.zeros(total_experts, dtype=torch.int32, device=ids.device)
"""


def render(source, output):
    raw = source.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest not in MEASURED_WRAPPERS:
        raise ValueError("Expected the selected CANN 9.2.0 FuseEP Python wrapper")
    script = raw.decode()
    for anchor in (ANCHOR, FUNCTION, LEGACY):
        if script.count(anchor) != 1:
            raise ValueError("Unexpected active FuseEP route source")
    candidate = script.replace(ANCHOR, ANCHOR + GUARD)
    candidate = candidate.replace(FUNCTION, HELPER + FUNCTION)
    candidate = candidate.replace(LEGACY, REPLACEMENT)
    compile(candidate, output.name, "exec")
    with output.open("x") as stream:
        stream.write(candidate)
    return {"base_sha256": digest, "candidate_sha256": sha256(candidate.encode()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    print(json.dumps(render(**vars(parser.parse_args())), indent=2))
