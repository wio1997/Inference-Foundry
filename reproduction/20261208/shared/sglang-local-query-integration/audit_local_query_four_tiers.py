"""Check local query projection source compatibility on all admitted cold tiers."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex

from stage_local_prefill_query import BACKEND, backend_code, model_code, shard_code


MODEL_DEST = "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py"
BASELINES = {
    32768: "0dac1e939c6ec96b4313b70287c96863441dd79e01de39f0f134c6515c15003c",
    65536: "4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714",
    131072: "d12619dd84ebb7c6698d9181bbf905f7be1389aae9b590f99a4fed05b366d9f2",
    262144: "1396e2c88ed356d927cd3a8e623c80f1f507c08e9573b9d70b0be1e1889352e8",
}
BATCH = re.compile(rb"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) [^\n]+?\] Prefill batch, #new-seq: (\d+), #new-token: (\d+)")


def digest(data):
    return sha256(data).hexdigest()


def resolve_mount(mounts, path):
    candidates = [point for point in mounts if path.is_relative_to(point)]
    if not candidates:
        return None
    point = max(candidates, key=lambda location: len(location.parts))
    return mounts[point] / path.relative_to(point)


def chosen_sources(stage, args):
    mounts = {}
    for n, arg in enumerate(args):
        if n and args[n-1] == "-v":
            source, dest, *_ = arg.split(":")
            mounts[Path(dest)] = Path(source)
    models = resolve_mount(mounts, Path(MODEL_DEST))
    value, = (a[len("PYTHONPATH="):] for a in args if a.startswith("PYTHONPATH="))
    for item in value.split(":"):
        found = resolve_mount(mounts, Path(item) / "smla_query_parallel.py")
        if found is not None and found.is_file():
            return {"model": models, "backend": stage / BACKEND, "query_exchange": found}
    raise ValueError("No existing query exchange module in the mounted PYTHONPATH")


def shapes(log, clock):
    first = clock["SQLite_first_request_wall"]
    last = clock["SQLite_last_request_wall"]
    found = Counter()
    for stamp, dp, requests, tokens in BATCH.findall(log):
        stamp = datetime.strptime(stamp.decode(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        if first <= stamp and stamp + 1 <= last:
            found[(int(dp), int(requests), int(tokens))] += 1
    return [{"dp": dp, "new_requests": requests, "new_tokens": tokens, "batches": count}
            for (dp, requests, tokens), count in sorted(found.items())]


def inspect(tier, stage):
    assert (stage / "formal.exit").read_text().strip() == "0"
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    raw = accepted.read_bytes()
    assert digest(raw) == BASELINES[tier]
    phase, = (row for row in json.loads(raw)["phase_checks"] if row["phase"] == "formal" and row["input_tokens"] == tier)
    assert (phase["successful"], phase["output_tokens"], phase["max_concurrency"]) == (32, 1024, 16)
    assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
    launch = (stage / "launch.sh").read_bytes()
    args = shlex.split(launch.decode())
    startup = shlex.split(args[-1])
    assert [startup[startup.index(flag)+1] for flag in ("--tp-size", "--dp-size")] == ["16", "4"]
    params = chosen_sources(stage, args)
    operators = {"model": model_code, "backend": backend_code, "query_exchange": shard_code}
    sources = {}
    for kind, path in params.items():
        data = path.read_bytes()
        receipt = {"sha256": digest(data)}
        try:
            changed = operators[kind](data.decode())
            compile(changed, path.name, "exec")
        except (SyntaxError, ValueError) as error:
            receipt["error"] = str(error)
        else:
            receipt["candidate_sha256"] = digest(changed.encode())
        sources[kind] = receipt
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    observed = shapes(log, phase["SQLite_timestamp_contract"])
    return {
        "input_tokens": tier, "accepted_sha256": digest(raw), "launch_sha256": digest(launch),
        "scored_tps": phase["output_tokens_per_s"], "sources": sources,
        "sharded_prefill_enabled": "SGLANG_NPU_SMLA_QUERY_ROW_SHARD=1" in args,
        "supported_ratio1": "SGLANG_G48_RATIO1_ACCEPTED=1" in args,
        "server_log_sha256": digest(log), "prefill_log_shapes": observed,
        "observed_8192_token_single_request_batches": sum(row["batches"] for row in observed
                                                          if (row["new_requests"], row["new_tokens"]) == (1, 8192)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs=4, type=Path)
    arguments = parser.parse_args()
    results = [inspect(tier, stage) for tier, stage in zip(BASELINES, arguments.stages)]
    print(json.dumps({"scope": "Admitted cold-tier host source checks and complete-second batch logs; no candidate execution.",
                      "profiles": results}, indent=2, allow_nan=False))
