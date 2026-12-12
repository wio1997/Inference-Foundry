"""Map the qualified cold 64K sampled tiers onto the new capture grid."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from audit_tp4_adaptive_diagnostic import GATHER, GRAPH, RANKS


GRID = (4, 8, 12, 16, 20)


def replay(log, first, last, expected_steps):
    gathers, graphs = defaultdict(dict), defaultdict(dict)
    for rank, step, size, vector, epoch in GATHER.findall(log):
        timestamp = int(epoch) / 1e9
        if first <= timestamp <= last:
            rank, step = int(rank), int(step)
            assert rank not in gathers[step]
            gathers[step][rank] = (int(size), tuple(map(int, vector.split(b","))), timestamp)
    for rank, step, size, global_size, rows, ran, epoch, _ in GRAPH.findall(log):
        if first <= int(epoch) / 1e9 <= last:
            rank, step = int(rank), int(step)
            assert rank not in graphs[step]
            graphs[step][rank] = tuple(map(int, (size, global_size, rows, ran)))
    assert expected_steps > 0 and len(gathers) == len(graphs) == expected_steps
    floors = Counter()
    cohorts, quarters = defaultdict(Counter), defaultdict(Counter)
    for step, gathered in gathers.items():
        assert gathered.keys() == RANKS
        _, tiers, timestamp = gathered[0]
        assert len(tiers) == len(RANKS) and all(x[1] == tiers for x in gathered.values())
        assert all(len(set(tiers[i:i + 4])) == 1 for i in range(0, len(tiers), 4))
        active = {rank for rank, (count, _, _) in gathered.items() if count}
        assert active and graphs[step].keys() == active
        observed = graphs[step].values()
        assert {x[2:] for x in observed} == {(GRID[-1], 1)}
        assert all(gathered[rank][0] == sample[0] for rank, sample in graphs[step].items())
        global_size, = {x[1] for x in observed}
        assert global_size == max(x[0] for x in gathered.values())
        floor = max(tiers)
        assert 0 < floor <= GRID[-1] and min(tiers) >= 0
        hit = GRID[bisect_left(GRID, floor)]
        quarter = min(4, 1 + int(4 * (timestamp - first) / (last - first)))
        floors[floor] += 1
        cohorts[global_size][hit] += 1
        quarters[quarter][hit] += 1
    new_rows = sum(rows * n for counts in cohorts.values() for rows, n in counts.items())
    reduced = sum(n for counts in cohorts.values() for rows, n in counts.items() if rows < GRID[-1])
    return {"sampled_steps": expected_steps, "floor_counts": floors,
            "projected_bucket_counts_by_global_batch_size": cohorts,
            "projected_bucket_counts_by_formal_wall_time_quarter": quarters,
            "sampled_steps_projected_to_shrink": reduced, "old_rows_across_samples": GRID[-1] * expected_steps,
            "projected_rows_across_same_samples": new_rows}


def audit(stage, receipt):
    prior_raw = receipt.read_bytes()
    prior = json.loads(prior_raw)
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    accepted_raw = accepted.read_bytes()
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    assert sha256(accepted_raw).hexdigest() == prior["accepted_phases_sha256"]
    assert sha256(log).hexdigest() == prior["server_log_sha256"]
    phase, = (p for p in json.loads(accepted_raw)["phase_checks"] if p["phase"] == "formal")
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    assert (phase["input_tokens"], phase["output_tokens"], phase["successful"], phase["max_concurrency"]) == (65536, 1024, 32, 16)
    first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
    assert last > first
    counts = replay(log, first, last, prior["steps_replayed_on_all_active_ranks"])
    return {"scope": "Recomputed on sampled formal-window steps with the observed budget and rank agreement held constant. Row counts do not predict wall time or generation throughput.",
            "prior_audit_sha256": sha256(prior_raw).hexdigest(), "source_server_log_sha256": prior["server_log_sha256"],
            "projected_graph_grid": GRID, **counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("receipt", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, sort_keys=True))
