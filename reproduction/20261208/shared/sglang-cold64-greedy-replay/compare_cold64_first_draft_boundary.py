"""Compare first draft forward and sampler boundaries on two traced replays."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
from struct import pack

from compare_cold64_native_verify_tail import arm, compare
from prepare_cold64_first_draft_boundary import DESTINATION, LINEAR_DESTINATION, REPLAY_IDS
from stage_cold64_layer_replay import normalized_launch


MARKER = b"TASK18_FIRST_DRAFT_BOUNDARY "
STAGE_MARKER = b"TASK18_FIRST_DRAFT_STAGE_SNAPSHOTS "
TENSORS = ("draft_ids", "draft_hidden", "draft_tokens")


def traced_launch(path):
    args = shlex.split((path / "launch.sh").read_text())
    matches = [i for i, value in enumerate(args)
               if any(value.endswith(f":{d}:ro") for d in (DESTINATION, LINEAR_DESTINATION))]
    assert len(matches) <= 2
    for index in reversed(matches):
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
    result = {name: a[name] == b[name] for name in
              ("draft_graph", "folded_sampler", "greedy_draft", *TENSORS)}
    result["base_logits"] = (a["base_logits"] == b["base_logits"]
                             if a["base_logits"] is not None and b["base_logits"] is not None else None)
    return result


def read_stage_snapshots(log):
    records = {}
    for line in log.read_bytes().splitlines():
        _, marker, payload = line.partition(STAGE_MARKER)
        if marker:
            record = json.loads(payload)
            key = record["request_id"], record["rank"]
            assert key not in records
            assert record["graph_output_matched"] and record["logical_rows"] == 4
            fields = record["stages"]
            assert {"positions", "embedding", "stage_0_hidden", "stage_1_hidden", "stage_2_hidden"} <= fields.keys()
            records[key] = record
    assert set(records) == {(rid, rank) for rid in REPLAY_IDS for rank in range(4)}
    return records


def first_stage_difference(a, b):
    assert a["stages"].keys() == b["stages"].keys()
    assert a["logical_rows"] == b["logical_rows"] and a["graph_rows"] == b["graph_rows"]
    fields = a["stages"]
    groups = [("positions",), ("embedding",)]
    if "stage_0_attn_input" in fields:
        groups.extend([
            ("stage_0_attn_input",), ("stage_0_q", "stage_0_kv"), ("stage_0_attention",),
            ("stage_0_wo_b_input",), ("stage_0_wo_b_partial",), ("stage_0_wo_b_output",),
            ("stage_0_hc_pre", "stage_0_hidden"),
        ])
        start = 1
    else:
        start = 0
    groups.extend(tuple(name for name in sorted(fields) if name.startswith(f"stage_{i}_")) for i in range(start, 3))
    for group in groups:
        changed = [name for name in group if a["stages"][name] != b["stages"][name]]
        if changed:
            return changed
    return []


def summarize(pair, previous, stage_snapshots=False):
    assert all((path / "pair.exit").read_text().strip() == "0" for path in (pair, previous))
    rows, trace, raw_sha, log_sha = {}, {}, {}, {}
    controls, stages = {}, {}
    for name in ("global", "scoped"):
        baseline, candidate = (Path((path / f"{name}.path").read_text().strip()) for path in (previous, pair))
        assert traced_launch(baseline) == traced_launch(candidate)
        assert (baseline / "fixed-answer-65536.json").read_bytes() == (candidate / "fixed-answer-65536.json").read_bytes()
        rows[name], raw_sha[name] = arm(pair, name)
        assert [r["request_id"] for r in rows[name]] == list(REPLAY_IDS)
        log = candidate / "runtime/baseline/sglang/server.log"
        trace[name], log_sha[name] = read_snapshots(log, rows[name])
        if stage_snapshots:
            stages[name] = read_stage_snapshots(log)
        old, _ = arm(previous, name)
        controls[name] = [compare(a, b) for a, b in zip(old, rows[name])]
    result = {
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
    if stage_snapshots:
        result["draft_stage_provenance"] = {
            arm_name: [[stages[arm_name][rid, rank] for rank in range(4)] for rid in REPLAY_IDS]
            for arm_name in stages
        }
        result["first_stage_difference_between_arms"] = {
            rid: {rank: first_stage_difference(stages["global"][rid, rank], stages["scoped"][rid, rank])
                  for rank in range(4)}
            for rid in REPLAY_IDS
        }
        result["first_stage_difference_within_arm"] = {
            arm_name: {rank: first_stage_difference(*(arm_trace[rid, rank] for rid in REPLAY_IDS))
                       for rank in range(4)}
            for arm_name, arm_trace in stages.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--stage-snapshots", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.pair, args.previous, args.stage_snapshots), indent=2, allow_nan=False))
