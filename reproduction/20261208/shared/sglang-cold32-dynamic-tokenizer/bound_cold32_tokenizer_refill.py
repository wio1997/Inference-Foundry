"""Bound the slowest refill's route using the scored client and server clocks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


PROFILE = 32768
ALLOWANCES = (0.01, 0.10, 0.25, 1.0)


def load(stage, expected, formal, timeline, profile=PROFILE):
    path, = (stage / 'runtime/results/sglang').glob('*/accepted_phases.json')
    raw = path.read_bytes()
    clock, = (r['SQLite_timestamp_contract'] for r in json.loads(raw)['phase_checks']
              if r['phase'] == 'formal' and r['input_tokens'] == profile)
    routes_raw = (stage / 'runtime/refill_route_audit.jsonl').read_bytes()
    assert sha256(routes_raw).hexdigest() == expected['route_log_sha256']
    streams, bound = formal(path, timeline, profile)
    assert bound == expected['accepted_phases_sha256']
    first, last = clock['SQLite_first_request_wall'], clock['SQLite_last_request_wall']
    origin = min(t[0] for t in streams.values())
    end = max(t[-1] for t in streams.values())
    assert clock['SQLite_contained_by_CLI_wall'] and abs((end - origin) - (last - first)) < 0.001
    routes = sorted((r for r in map(json.loads, routes_raw.splitlines()) if first <= r['wall'] <= last), key=lambda r:r['wall'])
    assert len(streams) == len(routes) == len({r['rid'] for r in routes}) == 32
    clocked = {key: (row[0] - origin, row[1] - origin) for key, row in streams.items()}
    return clocked, routes, [r['wall'] - first for r in routes]


def bound(arm, target, match):
    requests, routes, times = arm
    start, first = requests[target]
    results = []
    for err in ALLOWANCES:
        edges = {k: [i for i, t in enumerate(times) if lo - err <= t <= hi + err]
                 for k, (lo, hi) in requests.items()}
        options = match(edges, target)
        record = {'clock_allowance_s': err, 'feasible_routes': len(options)}
        if options:
            lo, hi = times[options[0]], times[options[-1]]
            record.update({'route_ordinals': [i + 1 for i in options], 'possible_dp_groups': sorted({routes[i]['selected'] for i in options}),
                           'submit_to_route_s': [lo - start, hi - start], 'route_to_first_s': [first - hi, first - lo]})
        results.append(record)
    assert any(row['feasible_routes'] for row in results)
    return {'submit_from_start_s': start, 'first_from_start_s': first, 'ttft_s': first - start, 'bounds': results}


def audit(control, candidate, pair_path, formal, timeline, match):
    raw = pair_path.read_bytes()
    pair = json.loads(raw)
    old = load(control, pair['baseline'], formal, timeline)
    new = load(candidate, pair['dynamic_batch_tokenizer'], formal, timeline)
    assert old[0].keys() == new[0].keys()
    first_waves = [set(sorted(arm[0], key=lambda k: arm[0][k][0])[:16]) for arm in (old, new)]
    assert first_waves[0] == first_waves[1]
    refill = new[0].keys() - first_waves[0]
    slowest = max(refill, key=lambda k: new[0][k][1] - new[0][k][0])
    return {'scope': 'Feasible one-to-one assignments under host wall-clock allowances. Client UUIDs and route RIDs are not directly joined.',
            'pair_sha256': sha256(raw).hexdigest(), 'target_frozen_input_sha256': slowest,
            'control': bound(old, slowest, match), 'candidate': bound(new, slowest, match)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('control', 'candidate', 'pair', 'formal_reader', 'timeline_reader', 'assignment_reader'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.control, args.candidate, args.pair, run_path(str(args.formal_reader))['formal'],
                           run_path(str(args.timeline_reader))['load_times'],
                           run_path(str(args.assignment_reader))['feasible_pinned_routes']), indent=2))
