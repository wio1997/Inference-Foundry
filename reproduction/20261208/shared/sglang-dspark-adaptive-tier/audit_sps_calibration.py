"""Verify the native SPS fit against the retained four-DP step measurements."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, median


ROUND_WARMUP_STEPS = 8


def audit(root):
    def read(name):
        return (root / name).read_bytes()

    files = {name: read(name) for name in (
        "dspark-sps.json", "dspark-sps.json.manifest.json", "dspark-sps.records.jsonl", "dspark-sps.rounds.jsonl")}
    table = json.loads(files["dspark-sps.json"])
    manifest = json.loads(files["dspark-sps.json.manifest.json"])
    assert manifest["simulate_acc_len"] == 1.0 and manifest["settings"]["input_len"] == 65536
    assert manifest["dp_size"] == 4 and manifest["fracs"] is None
    sizes = [1, 2, 3, 4]
    assert manifest["batch_size_per_rank_sweep"] == sizes
    width = manifest["verify_num_draft_tokens"]

    steps = defaultdict(dict)
    for raw in files["dspark-sps.records.jsonl"].splitlines():
        row = json.loads(raw)
        bs, repeat, rank = row["batch_size_per_rank"], row["repeat"], row["dp_rank"]
        assert bs in sizes and row["batch_size"] == 4 * bs and rank in range(4)
        if row["num_running_reqs"] == bs and row["num_verify_tokens"] >= bs * width and row["step_time"] > 0:
            key = (bs, repeat, row["forward_ct"])
            assert rank not in steps[key]
            steps[key][rank] = (row["step_time"], row["num_verify_tokens"])

    rounds = [json.loads(raw) for raw in files["dspark-sps.rounds.jsonl"].splitlines()]
    assert {record["batch_size_per_rank"] for record in rounds} == set(sizes)
    counts = {bs: 0 for bs in sizes}
    rates = defaultdict(list)
    graph_rows = defaultdict(set)
    reported_rounds = set()
    for record in rounds:
        bs, repeat = record["batch_size_per_rank"], record["repeat"]
        assert (bs, repeat) not in reported_rounds
        reported_rounds.add((bs, repeat))
        assert record["frac"] is None and record["batch_tokens"] == bs * width
        aligned = [ranks for (current, run, _), ranks in sorted(steps.items())
                   if (current, run) == (bs, repeat) and len(ranks) == 4]
        steady = aligned[ROUND_WARMUP_STEPS:]
        assert len(steady) == record["num_steady_steps"] and steady
        counts[bs] += len(steady)
        rate = 1 / median(fmean(timing[0] for timing in ranks.values()) for ranks in steady)
        assert math.isclose(rate, record["steps_per_sec"], rel_tol=1e-10)
        rates[bs].append(rate)
        graph_rows[bs].update(rows for ranks in steady for _, rows in ranks.values())
    assert table["sample_batch_tokens"] == [bs * width for bs in sizes]
    assert len(table["sample_steps_per_sec"]) == len(sizes)
    assert all(math.isfinite(rate) and math.isclose(rate, median(rates[bs]), rel_tol=1e-10)
               for bs, rate in zip(sizes, table["sample_steps_per_sec"], strict=True))
    qualified = all(counts[bs] >= manifest["settings"]["min_steady_steps"] for bs in sizes)
    return {"scope": "Native SPS calibration with simulated acceptance. Rates describe aligned service steps, not formal throughput.",
            "matching_step_counts_per_dp_batch_size": counts, "full_steady_step_coverage": qualified,
            "verify_rows_per_request": width, "profile_context_tokens": 65536,
            "observed_graph_rows_per_dp_batch_size": {bs: sorted(rows) for bs, rows in graph_rows.items()},
            "sample_batch_tokens": table["sample_batch_tokens"], "sample_steps_per_sec": table["sample_steps_per_sec"],
            "source_sha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
