"""Check actual TP4 graph replay and cross-rank verify-tier observations."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


GATHER = re.compile(rb"TASK18_TP4_TIER_GATHER tp=(\d+) step=(\d+) bs=(\d+) global_tiers=([0-9,\-]+) epoch_ns=(\d+)")
GRAPH = re.compile(rb"TASK18_TP4_TIER_GRAPH tp=(\d+) step=(\d+) bs=(\d+) global_bs=(\d+) rows=(\d+) replay=([01]) epoch_ns=(\d+)(?: native_rows=(\d+))?")
RANKS = set(range(16))


def reported_kv_capacity(server_log):
    values = {int(value) for value in re.findall(rb"max_total_num_tokens=(\d+), chunked_prefill_size=", server_log)}
    capacity, = values
    return capacity


def summarize(log, first, last, width):
    gathers, graphs = defaultdict(dict), defaultdict(dict)
    for rank, step, bs, vector, epoch in GATHER.findall(log):
        if first <= int(epoch) / 1e9 <= last:
            tp, ct = int(rank), int(step)
            assert tp in RANKS and tp not in gathers[ct]
            tiers = tuple(int(value) for value in vector.split(b","))
            assert len(tiers) == 16
            gathers[ct][tp] = (int(bs), tiers)
    for rank, step, bs, global_bs, rows, replay, epoch, native_rows in GRAPH.findall(log):
        if first <= int(epoch) / 1e9 <= last:
            tp, ct = int(rank), int(step)
            assert tp in RANKS and tp not in graphs[ct]
            graphs[ct][tp] = tuple(map(int, (bs, global_bs, rows, replay, native_rows or b"0")))
    assert gathers, "No formal-window cross-rank tier observations"
    complete, agreed, all_replay, reduced = 0, 0, 0, 0
    rank_replays, rows_histogram = Counter(), Counter()
    native_compared, native_reduced = 0, 0
    for ct, ranks in gathers.items():
        if ranks.keys() != RANKS:
            continue
        complete += 1
        assert len({sample[1] for sample in ranks.values()}) == 1, "Gathered tier values disagree across ranks"
        active = {tp for tp, (bs, _) in ranks.items() if bs > 0}
        if not active or graphs[ct].keys() != active:
            continue
        agreed += 1
        for tp, (bs, _, _, _, _) in graphs[ct].items():
            assert ranks[tp][0] == bs
        if not all(replay and rows > 0 for _, _, rows, replay, _ in graphs[ct].values()):
            continue
        row_sizes = {rows for _, _, rows, _, _ in graphs[ct].values()}
        reference_sizes = {global_bs * width for _, global_bs, _, _, _ in graphs[ct].values()}
        native_sizes = {native_rows for _, _, _, _, native_rows in graphs[ct].values()}
        assert len(row_sizes) == len(reference_sizes) == len(native_sizes) == 1, "Active ranks disagree on verify graph shape"
        all_replay += 1
        rank_replays.update(active)
        rows, = row_sizes
        rows_histogram[rows] += 1
        reduced += rows < min(reference_sizes)
        native_rows, = native_sizes
        if native_rows:
            assert native_rows >= min(reference_sizes)
            native_compared += 1
            native_reduced += rows < native_rows
    return {"gathered_steps": len(gathers), "steps_with_all_16_gather_ranks": complete,
            "steps_with_all_active_graph_records": agreed, "steps_replayed_on_all_active_ranks": all_replay,
            "steps_below_full_block_rows_on_all_active_ranks": reduced,
            "steps_with_native_bucket_comparison": native_compared,
            "steps_below_native_bucket_rows_on_all_active_ranks": native_reduced,
            "replays_per_active_rank": dict(rank_replays), "agreed_graph_rows_by_step": dict(rows_histogram)}


def audit(stage):
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    raw = accepted.read_bytes()
    payload = json.loads(raw)
    for kind, count in (("warmup", 16), ("formal", 32)):
        phase, = (row for row in payload["phase_checks"] if row["phase"] == kind)
        assert (phase["input_tokens"], phase["output_tokens"], phase["successful"], phase["max_concurrency"]) == (65536, 1024, count, 16)
        assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
    table = json.loads((stage / "runtime/sps-calibration/dspark-sps.json").read_bytes())
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    result = summarize(log, clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"], table["sample_batch_tokens"][0])
    return {"scope": "Diagnostic with sampled host and graph-replay events. Exclude diagnostic timing from the formal score.",
            "accepted_phases_sha256": sha256(raw).hexdigest(), "server_log_sha256": sha256(log).hexdigest(),
            "fixed_answer_sha256": sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest(),
            "reported_kv_capacity_per_dp": reported_kv_capacity(log), **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    print(json.dumps(audit(parser.parse_args().stage), indent=2, allow_nan=False))
