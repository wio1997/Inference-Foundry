"""Compare first draft forward and sampler boundaries on two traced replays."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
from struct import pack

from compare_cold64_native_verify_tail import arm, compare
from prepare_cold64_first_draft_boundary import DESTINATION, REPLAY_IDS
from stage_cold64_layer_replay import normalized_launch


MARKER = b"TASK18_FIRST_DRAFT_BOUNDARY "
TENSORS = ("draft_ids", "draft_hidden", "base_logits", "draft_tokens")


def traced_launch(path):
    args = shlex.split((path / "launch.sh").read_text())
    matches = [i for i, value in enumerate(args) if value.endswith(f":{DESTINATION}:ro")]
    assert len(matches) <= 1
    for index in matches:
        assert args[index - 1] == "-v"
        del args[index - 1:index + 1]
    return normalized_launch(args, path)


def read_snapshots(log, requests):
    trace = {}
    raw = log.read_bytes()
    for line in raw.splitlines():
        _, marker, payload = line.partition(MARKER)
        if marker:
            row = json.loads(payload)
            key = row["request_id"], row["rank"]
            assert key not in trace and row["prefix_tokens"] == 65536
            trace[key] = row
    assert set(trace) == {(rid, rank) for rid in REPLAY_IDS for rank in range(4)}
    for request in requests:
        native = request["native_verify"][0]
        assert native["prefix_len"] == 65536 and native["verify_len"] == 5
        for rank in range(4):
            observed = trace[(request["request_id"], rank)]["draft_tokens"]
            fmt = {"torch.int32": "i", "torch.int64": "q"}[observed["dtype"]]
            assert observed["shape"] == [1, 4]
            assert sha256(pack("<" + fmt * 4, *native["draft_tokens"])).hexdigest() == observed["sha256"]
    return trace, sha256(raw).hexdigest()


def compare_boundaries(a, b):
    assert a["rank"] == b["rank"]
    return {name: a[name] == b[name] for name in
            ("draft_graph", "folded_sampler", "greedy_draft", *TENSORS)}


def summarize(pair, previous):
    assert all((path / "pair.exit").read_text().strip() == "0" for path in (pair, previous))
    rows, trace, raw_sha, log_sha = {}, {}, {}, {}
    controls = {}
    for name in ("global", "scoped"):
        baseline, candidate = (Path((path / f"{name}.path").read_text().strip()) for path in (previous, pair))
        assert traced_launch(baseline) == traced_launch(candidate)
        assert (baseline / "fixed-answer-65536.json").read_bytes() == (candidate / "fixed-answer-65536.json").read_bytes()
        rows[name], raw_sha[name] = arm(pair, name)
        assert [r["request_id"] for r in rows[name]] == list(REPLAY_IDS)
        trace[name], log_sha[name] = read_snapshots(candidate / "runtime/baseline/sglang/server.log", rows[name])
        old, _ = arm(previous, name)
        controls[name] = [compare(a, b) for a, b in zip(old, rows[name])]
    return {
        "input_sha256": rows["global"][0]["input_sha256"],
        "raw_replay_sha256": raw_sha,
        "raw_log_sha256": log_sha,
        "within_arm": {
            name: {rank: compare_boundaries(*(arm_trace[rid, rank] for rid in REPLAY_IDS))
                   for rank in range(4)}
            for name, arm_trace in trace.items()
        },
        "between_arms": {
            rid: {rank: compare_boundaries(trace["global"][rid, rank], trace["scoped"][rid, rank])
                  for rank in range(4)}
            for rid in REPLAY_IDS
        },
        "traced_replay_comparison": [compare(a, b) for a, b in zip(rows["global"], rows["scoped"])],
        "untraced_vs_traced": controls,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.pair, args.previous), indent=2, allow_nan=False))
