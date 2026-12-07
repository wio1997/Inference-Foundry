"""Check that a measured xLLM run exercised its declared indexer path."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex


MARKER = re.compile(
    r"DeepSeek-V4.1 native QLI V2 submitted: ratio=(\d+) rows=(\d+) "
    r"index_dtype=(\S+) scale_dtype=(\S+) mode=(\d+) candidate_block_size=(\d+)"
)


def audit(run, dtype, engine):
    engine_observed = (run / "build.sha256").read_text().split()[0]
    if engine_observed != engine:
        raise ValueError("The measured engine bytes differ from the grouped candidate")
    observed = {}
    for rank in range(16):
        args = shlex.split((run / f"rank-{rank}.argv").read_text())
        flag, = (arg for arg in args if arg.startswith("--indexer_cache_dtype="))
        if flag.split("=", 1)[1] != dtype:
            raise ValueError(f"Rank {rank} indexer dtype differs from the expected arm")
        log = (run / f"rank-{rank}.log").read_bytes()
        rows = [
            {"compress_ratio": int(ratio), "rows": int(count), "index_dtype": key, "scale_dtype": scale,
             "candidate_mode": int(mode), "candidate_block_size": int(block)}
            for ratio, count, key, scale, mode, block in MARKER.findall(log.decode(errors="replace"))
        ]
        if rows:
            if any(row["index_dtype"] != "torch.int8" or row["scale_dtype"] != "torch.float16"
                   or row["candidate_block_size"] != 8 or row["rows"] <= 0 for row in rows):
                raise ValueError(f"Rank {rank} reported an invalid native indexer witness")
            observed[str(rank)] = {"calls": rows, "rank_log_snapshot_sha256": hashlib.sha256(log).hexdigest()}
    ratios = {row["compress_ratio"] for rank in observed.values() for row in rank["calls"]}
    provider = run / "grouped-int8-provider.sha256"
    manifest_digest = None
    if dtype == "int8":
        if ratios != {1, 2} or not provider.is_file():
            raise ValueError("Expected real C1 and C2 QLI V2 submissions and a provider manifest")
        data = provider.read_bytes()
        rows = [line.partition("  ") for line in data.decode().splitlines()]
        expected = {"task18_xllm_v41_attention.so", "libcust_opapi.so", "cust_aicpu_kernel.json"}
        if (len(rows) != 3 or {Path(path).name for _, _, path in rows} != expected
                or any(not re.fullmatch(r"[a-f0-9]{64}", digest) for digest, _, _ in rows)):
            raise ValueError("Expected bridge, ACLNN API, and AiCPU registry digests")
        manifest_digest = hashlib.sha256(data).hexdigest()
    elif ratios or provider.exists():
        raise ValueError("The auto control unexpectedly enabled grouped INT8")
    return {"scope": "Serving ranks, indexer dtype and first actual native submissions by ratio. "
                     "Independent request qualification supplies the correctness and timing checks.",
            "engine_sha256": engine_observed, "dtype": dtype, "checked_rank_commands": 16,
            "observed_native_ratios": sorted(ratios), "provider_manifest_sha256": manifest_digest,
            "rank_witnesses": observed}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("dtype", choices=("auto", "int8"))
    cli.add_argument("engine_sha256")
    args = cli.parse_args()
    print(json.dumps(audit(args.run, args.dtype, args.engine_sha256), indent=2))
