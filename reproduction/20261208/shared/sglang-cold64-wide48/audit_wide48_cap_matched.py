"""Compare the two cold 64K arms only if their runtime KV pools match."""

import argparse
import json
from pathlib import Path
import re

from audit_cold64_wide48 import audit
from stage_wide48_headroom import CANDIDATE_CAP, DPS, INPUT_TOKENS, OUTPUT_TOKENS, PAGE_TOKENS, SERVER_BATCH


SCHEDULER = re.compile(r"max_total_num_tokens=(\d+), chunked_prefill_size=(\d+), "
                       r"max_prefill_tokens=(\d+), max_running_requests=(\d+)")


def scheduled_capacity(arm, rows):
    log = arm / "runtime/baseline/sglang/server.log"
    receipts = {tuple(map(int, entry)) for entry in SCHEDULER.findall(log.read_text(errors="replace"))}
    assert len(receipts) == 1, receipts
    pool_tokens, chunk_rows, max_prefill_tokens, max_requests = receipts.pop()
    assert (chunk_rows, max_prefill_tokens, max_requests) == (rows, 131072, SERVER_BATCH // DPS)
    assert max_requests * (INPUT_TOKENS + OUTPUT_TOKENS) <= pool_tokens <= CANDIDATE_CAP
    assert pool_tokens % PAGE_TOKENS == 0
    return {"pool_tokens": pool_tokens, "chunk_rows": rows, "max_requests_per_dp": SERVER_BATCH // DPS}


def matched(root, tools):
    binding = json.loads((root / "fresh-wide48-pair.json").read_bytes())
    assert binding["kv_token_cap"] == CANDIDATE_CAP
    narrow = (root / binding["narrow_stage"]).resolve(strict=True)
    wide = (root / binding["wide_stage"]).resolve(strict=True)
    left, right = scheduled_capacity(narrow, 8192), scheduled_capacity(wide, 12288)
    assert left["pool_tokens"] == right["pool_tokens"], (left, right)
    proof = audit(wide, narrow, tools, fresh_pair=root)
    proof["scope"] = "Same-host cold 64K pair with identical observed KV capacity and concurrency."
    proof["runtime_geometry"] = {"narrow": left, "wide": right}
    proof["eligible_as_cap_matched_width_comparison"] = True
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tools", type=Path)
    args = parser.parse_args()
    print(json.dumps(matched(args.root, args.tools), indent=2, allow_nan=False))
