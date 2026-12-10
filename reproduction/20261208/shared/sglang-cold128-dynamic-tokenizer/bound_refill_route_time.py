"""Bound a cold-refill request's dispatch time using existing formal evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


SKEW_BUDGETS_SECONDS = (0.01, 0.10, 0.25, 1.0)


def feasible_pinned_routes(edges, target):
    """Return target routes that allow a full one-to-one matching."""
    feasible = []
    others = sorted((key for key in edges if key != target), key=lambda key: (len(edges[key]), key))
    for pinned in edges[target]:
        assigned = {pinned: target}

        def assign(key, seen):
            for route in edges[key]:
                if route in seen:
                    continue
                seen.add(route)
                if route not in assigned or assign(assigned[route], seen):
                    assigned[route] = key
                    return True
            return False

        if all(assign(key, {pinned}) for key in others):
            feasible.append(pinned)
    return feasible


def bounds(stage, expected, target, formal, load_times):
    acceptance, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    streams, digest = formal(acceptance, load_times, 131072)
    assert digest == expected["accepted_phases_sha256"]
    clock = next(row["SQLite_timestamp_contract"] for row in json.loads(acceptance.read_bytes())["phase_checks"]
                 if row["input_tokens"] == 131072 and row["phase"] == "formal")
    first, last = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
    mono_first = min(row[0] for row in streams.values())
    mono_last = max(row[-1] for row in streams.values())
    assert clock["SQLite_contained_by_CLI_wall"] and abs((mono_last - mono_first) - (last - first)) < 1e-3

    route_bytes = (stage / "runtime/refill_route_audit.jsonl").read_bytes()
    assert sha256(route_bytes).hexdigest() == expected["route_log_sha256"]
    all_routes = list(map(json.loads, route_bytes.splitlines()))
    routes = sorted((row for row in all_routes if first <= row["wall"] <= last), key=lambda row: row["wall"])
    assert len(routes) == len(streams) == len({row["rid"] for row in routes}) == 32
    request_windows = {key: (row[0] - mono_first, row[1] - mono_first) for key, row in streams.items()}
    times = [row["wall"] - first for row in routes]
    submit, first_token = request_windows[target]
    trials = []
    for skew in SKEW_BUDGETS_SECONDS:
        edges = {key: [i for i, time in enumerate(times) if start - skew <= time <= token + skew]
                 for key, (start, token) in request_windows.items()}
        candidates = feasible_pinned_routes(edges, target)
        receipt = {"clock_skew_allowance_s": skew, "feasible_route_count": len(candidates)}
        if candidates:
            lo, hi = times[candidates[0]], times[candidates[-1]]
            receipt.update({
                "route_elapsed_bounds_s": [lo, hi],
                "submit_to_route_bounds_s": [lo - submit, hi - submit],
                "route_to_first_token_bounds_s": [first_token - hi, first_token - lo],
                "possible_dp_groups": sorted({routes[i]["selected"] for i in candidates}),
                "possible_route_ordinals": [i + 1 for i in candidates],
            })
        trials.append(receipt)
    assert any(row["feasible_route_count"] for row in trials)
    return {"accepted_phases_sha256": digest, "route_log_sha256": expected["route_log_sha256"],
            "client_submit_elapsed_s": submit, "client_first_token_elapsed_s": first_token, "bounds": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "pair", "identity", "formal_reader", "timeline_reader"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pair_source = args.pair.read_bytes()
    identity = json.loads(args.identity.read_bytes())
    assert sha256(pair_source).hexdigest() == identity["formal_pair_sha256"]
    target = identity["slowest_dynamic_refill"]["request_sha256"]
    pair = json.loads(pair_source)
    formal = run_path(str(args.formal_reader))["formal"]
    load_times = run_path(str(args.timeline_reader))["load_times"]
    result = {
        "scope": "Wall-time feasibility bounds from 32 logical client requests and 32 server routes on the same host, under the specified skew allowances. No direct request-ID join.",
        "request_sha256": target,
        "baseline": bounds(args.baseline, pair["baseline"], target, formal, load_times),
        "dynamic_batch_tokenizer": bounds(args.candidate, pair["dynamic_batch_tokenizer"], target, formal, load_times),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
