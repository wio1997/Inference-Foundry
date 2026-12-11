"""Compare draft KV snapshots from two matched-residency cold 64K replays."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shlex

from compare_cold64_native_verify_tail import arm, compare
from stage_cold64_layer_replay import normalized_launch


MARKER = b"TASK18_DRAFT_PREFILL_KV "


def read_snapshots(log):
    rows = defaultdict(list)
    raw = log.read_bytes()
    for line in raw.splitlines():
        _, marker, payload = line.partition(MARKER)
        if marker:
            row = json.loads(payload)
            assert row["positions"] == [65408, 65535] and row["committed_rows"] == 128
            assert row["stages"]
            rows[row["rank"]].append(row)
    assert len(rows) == 4 and all(len(items) == 2 for items in rows.values()), {
        rank: len(items) for rank, items in rows.items()
    }
    return dict(rows), hashlib.sha256(raw).hexdigest()


def compare_snapshots(left, right):
    assert left["rank"] == right["rank"]
    assert left["layout"] == right["layout"] and left["page_size"] == right["page_size"]
    assert [s["layer"] for s in left["stages"]] == [s["layer"] for s in right["stages"]]
    return {
        "same_target_hidden": left["target_hidden_sha256"] == right["target_hidden_sha256"],
        "stages": [
            {
                "layer": a["layer"],
                "same_projection": a["projected_kv_sha256"] == b["projected_kv_sha256"],
                "same_quantized_data": a["stored_data_sha256"] == b["stored_data_sha256"],
                "same_scales": a["stored_scales_sha256"] == b["stored_scales_sha256"],
            }
            for a, b in zip(left["stages"], right["stages"], strict=True)
        ],
    }


def summarize(pair, previous):
    assert (pair / "pair.exit").read_text().strip() == "0"
    assert (previous / "pair.exit").read_text().strip() == "0"
    samples, request_digest, log_digest, snapshots, old_vs_traced = {}, {}, {}, {}, {}
    for name in ("global", "scoped"):
        base, trace = (Path((p / f"{name}.path").read_text().strip()) for p in (previous, pair))
        proof = json.loads((pair / f"{name}-launch.json").read_bytes())
        assert proof["prefill_kv_trace"] and proof["native_tail_dump"]
        assert not proof["draft_wob_aicpu"] and not proof["target_verify_aicpu"]
        bound = [normalized_launch(shlex.split((p / "launch.sh").read_text()), p)
                 for p in (base, trace)]
        assert bound[0] == bound[1]
        assert (base / "fixed-answer-65536.json").read_bytes() == (trace / "fixed-answer-65536.json").read_bytes()
        snapshots[name], log_digest[name] = read_snapshots(trace / "runtime/baseline/sglang/server.log")
        samples[name], request_digest[name] = arm(pair, name)
        old, _ = arm(previous, name)
        old_vs_traced[name] = [compare(a, b) for a, b in zip(old, samples[name], strict=True)]
    global_rows = snapshots["global"]
    scoped_rows = snapshots["scoped"]
    assert global_rows.keys() == scoped_rows.keys()
    return {
        "raw_server_log_sha256": log_digest,
        "raw_replay_sha256": request_digest,
        "input_sha256": samples["global"][0]["input_sha256"],
        "snapshot_rows_by_arm": snapshots,
        "within_arm": {
            name: {rank: compare_snapshots(*rows) for rank, rows in arm_rows.items()}
            for name, arm_rows in snapshots.items()
        },
        "between_arms": {
            rank: [compare_snapshots(a, b) for a, b in zip(global_rows[rank], scoped_rows[rank], strict=True)]
            for rank in sorted(global_rows)
        },
        "traced_replay_comparison": [
            compare(a, b) for a, b in zip(samples["global"], samples["scoped"], strict=True)
        ],
        "untraced_vs_traced": old_vs_traced,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.pair, args.previous), indent=2, allow_nan=False))
