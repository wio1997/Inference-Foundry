"""Verify the V3 provider and actual serving path in a formal xLLM arm."""

from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

from verify_qli_v3_model_witness import MARKER


BRIDGE = "9c697711601be21d5286ffcb103ab6d8d1648bc8091060f79f2c1fca69601fb0"


def check(run, dtype, engine):
    if dtype != "int8" or (run / "build.sha256").read_text().split()[0] != engine:
        raise ValueError("Unexpected xLLM engine or indexer cache dtype")
    provider = (run / "grouped-int8-provider.sha256").read_bytes()
    bridge, = [line.split()[0] for line in provider.decode().splitlines()
               if line.endswith("/qli_v3_probe.so")]
    if bridge != BRIDGE:
        raise ValueError("The run did not bind the qualified V3 provider")

    ranks = []
    for rank in range(16):
        argv = (run / f"rank-{rank}.argv").read_bytes()
        arguments = shlex.split(argv.decode())
        if "--indexer_cache_dtype=int8" not in arguments:
            raise ValueError(f"Rank {rank} did not use INT8 indexer keys")
        log = (run / f"rank-{rank}.log").read_bytes()
        message = log.decode(errors="replace")
        rows = [tuple(map(int, match)) for match in MARKER.findall(message)]
        modes = {(ratio, mode) for ratio, count, mode in rows if count > 0}
        if modes != {(1, 1), (1, 2), (2, 3)}:
            raise ValueError(f"Rank {rank} is missing a native QLI mode")
        if "Python serving ACL graph replay: model=DeepseekV41ForCausalLM " not in message:
            raise ValueError(f"Rank {rank} is missing a target graph replay")
        ranks.append({"rank": rank, "qli_submissions": rows,
                      "argv_sha256": sha256(argv).hexdigest(), "log_sha256": sha256(log).hexdigest()})
    return {"engine_sha256": engine, "provider_manifest_sha256": sha256(provider).hexdigest(),
            "rows_format": ["compression_ratio", "query_rows", "candidate_mode"], "ranks": ranks}


if __name__ == "__main__":
    run, dtype, engine = sys.argv[1:]
    print(json.dumps(check(Path(run), dtype, engine), indent=2))
