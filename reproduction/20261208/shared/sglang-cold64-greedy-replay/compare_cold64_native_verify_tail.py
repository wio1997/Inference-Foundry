"""Locate the first native DSpark decision that differs on the observed long tail."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex


FIELDS = ("prefix_len", "verify_len", "acc_len", "correct_drafts", "cap_trim", "bonus_token", "draft_tokens")
PROFILE = 65536


def read_arm(directory):
    assert (directory / "formal.exit").read_text().strip() == "0"
    raw = (directory / "runtime/greedy-replay/samples.jsonl").read_bytes()
    metadata = json.loads((directory / "greedy-replay.json").read_bytes())
    digest = sha256(raw).hexdigest()
    assert metadata["samples_sha256"] == digest and metadata["output_tokens"] == 1024
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 2 and [r["occurrence"] for r in rows] == [1, 2]
    assert all(r["dp"] == 0 and r["input_sha256"] == metadata["input_sha256"] for r in rows)
    if "visible_samples_sha256" in metadata:
        visible = (directory / "runtime/greedy-replay/visible-samples.jsonl").read_bytes()
        assert sha256(visible).hexdigest() == metadata["visible_samples_sha256"]
        completed = [json.loads(line) for line in visible.splitlines()]
        assert len(completed) == len(rows)
        assert all(all(final[key] == value for key, value in early.items())
                   for early, final in zip(completed, rows))
    return rows, digest


def arm(pair, name):
    return read_arm(Path((pair / f"{name}.path").read_text().strip()))


def check_native_commits(request):
    expected = request["generated_token_ids"][1:]
    emitted = []
    in_sequence = True
    visible_records = 0
    trailing_records = 0
    for row in request["native_verify"]:
        if len(emitted) >= len(expected):
            trailing_records += 1
            continue
        visible_records += 1
        in_sequence &= row["prefix_len"] == PROFILE + len(emitted)
        committed = row["acc_len"]
        if committed > 0:
            emitted.extend(row["draft_tokens"][:committed - 1])
            emitted.append(row["bonus_token"])
    complete = len(emitted) >= len(expected)
    return {
        "prefix_lengths_follow_commit_counts": in_sequence,
        "observed_post_first_tokens_match_native_commits": complete and expected == emitted[:len(expected)],
        "native_committed_tokens": len(emitted),
        "observed_post_first_tokens": len(expected),
        "records_reaching_observed_end": visible_records,
        "native_records_after_observed_end": trailing_records,
    }


def compare(left, right):
    assert left["input_sha256"] == right["input_sha256"]
    tokens = [r["generated_token_ids"] for r in (left, right)]
    assert all(len(seq) == 1024 for seq in tokens)
    prefix = next((i for i, (a, b) in enumerate(zip(*tokens)) if a != b), 1024)
    quality = [check_native_commits(r) for r in (left, right)]
    recorded = [r["native_verify"] for r in (left, right)]
    native = [rows[:check["records_reaching_observed_end"]] for rows, check in zip(recorded, quality)]
    changes = None
    for pos, (a, b) in enumerate(zip(*native), start=1):
        fields = [key for key in FIELDS if a[key] != b[key]]
        if fields:
            changes = {"ordinal": pos, "fields": fields, "prefix_lens": [a["prefix_len"], b["prefix_len"]],
                       "accept_lengths": [a["acc_len"], b["acc_len"]],
                       "correct_drafts": [a["correct_drafts"], b["correct_drafts"]],
                       "both_same_graph_key": a.get("verify_tokens_graph_key") == b.get("verify_tokens_graph_key")}
            break
    by_prefix = [{r["prefix_len"]: r for r in rows} for rows in native]
    counts = [Counter(r["prefix_len"] for r in rows) for rows in native]
    shared_conditions = [position for position in sorted(by_prefix[0].keys() & by_prefix[1].keys())
                         if PROFILE <= position and position - PROFILE + 1 <= prefix
                         and counts[0][position] == counts[1][position] == 1]
    contextual = None
    for position in shared_conditions:
        a, b = (mapping[position] for mapping in by_prefix)
        fields = [key for key in FIELDS if a[key] != b[key]]
        if fields:
            contextual = {
                "prefix_len": position, "fields": fields,
                "verify_lengths": [a["verify_len"], b["verify_len"]],
                "accept_lengths": [a["acc_len"], b["acc_len"]],
                "correct_drafts": [a["correct_drafts"], b["correct_drafts"]],
                "same_proposals": a["draft_tokens"] == b["draft_tokens"],
                "same_bonus": a["bonus_token"] == b["bonus_token"],
            }
            break
    return {
        "common_output_prefix_tokens": prefix, "first_native_record_difference": changes,
        "native_records_by_arm": [len(rows) for rows in recorded],
        "native_commit_bindings": quality,
        "native_prefixes_with_shared_observed_conditioning": len(shared_conditions),
        "first_difference_with_shared_observed_conditioning": contextual,
        "request_metadata": [
            {k: row[k] for k in ("verify_rounds", "proposed_drafts", "accepted_drafts",
                                 "native_verify_count_matches_terminal", "elapsed_s")}
            for row in (left, right)
        ],
    }


def summarize(pair, draft_job=None):
    assert (pair / "pair.exit").read_text().strip() == "0"
    (a, ad), (b, bd) = (arm(pair, name) for name in ("global", "scoped"))
    proof = {
        "input_sha256": a[0]["input_sha256"], "raw_sha256": {"global": ad, "scoped": bd},
        "repeat": {"global": compare(*a), "scoped": compare(*b)},
        "matched_global_vs_scoped": [compare(x, y) for x, y in zip(a, b)],
        "scope": "Cold exact formal tail input, DP0, native per-request Verify records and observed output tokens.",
    }
    if draft_job is not None:
        from stage_cold64_layer_replay import normalized_launch

        assert (draft_job / "run.exit").read_text().strip() == "0"
        control = Path((pair / "scoped.path").read_text().strip())
        candidate = Path((draft_job / "candidate.path").read_text().strip())
        startup = json.loads((draft_job / "launch-contrast.json").read_bytes())
        assert startup["draft_wob_aicpu"] and not startup["target_verify_aicpu"]
        old, new = (normalized_launch(shlex.split((d / "launch.sh").read_text()), d)
                    for d in (control, candidate))
        assert old == new
        assert (control / "fixed-answer-65536.json").read_bytes() == (candidate / "fixed-answer-65536.json").read_bytes()
        log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
        pattern = rb"TASK18_SCOPED_DRAFT_WOB_REDUCTION rank=(\d+) rows=(\d+)"
        hits = {int(rank): int(rows) for rank, rows in re.findall(pattern, log)}
        assert set(hits) == set(range(16)) and all(rows > 0 for rows in hits.values())
        current, digest = read_arm(candidate)
        proof["draft_wob"] = {
            "raw_sha256": digest, "verify_candidate_launch_sha256": startup["candidate_launch_sha256"],
            "captured_or_eager_callback_rows_by_rank": hits,
            "repeat": compare(*current),
            "matched_scoped_vs_draft": [compare(x, y) for x, y in zip(b, current)],
            "matched_global_vs_draft": [compare(x, y) for x, y in zip(a, current)],
        }
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", type=Path)
    p.add_argument("--draft-job", type=Path)
    a = p.parse_args()
    print(json.dumps(summarize(a.pair, a.draft_job), indent=2, allow_nan=False))
