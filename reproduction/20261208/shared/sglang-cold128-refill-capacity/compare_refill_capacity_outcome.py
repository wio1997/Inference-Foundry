"""Compare the qualified refill-capacity trial and its matched slow request."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import mean


def compare(baseline, candidate, pair, identity, formal_reader, timeline_reader, route_bounds):
    prior = json.loads(identity.read_bytes())
    summary = json.loads(pair.read_bytes())
    assert summary["baseline"]["accepted_phases_sha256"] == prior["dynamic_accepted_phases_sha256"]
    key = prior["slowest_dynamic_refill"]["request_sha256"]
    formal = run_path(str(formal_reader))["formal"]
    load_times = run_path(str(timeline_reader))["load_times"]
    bounds = run_path(str(route_bounds))["bounds"]

    arms = {}
    requests = {}
    for name, stage in (("baseline", baseline), ("refill_capacity", candidate)):
        accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
        values, pin = formal(accepted, load_times, 131072)
        expected = summary[name]
        assert pin == expected["accepted_phases_sha256"] and key in values
        first = min(ts[0] for ts in values.values())
        initial = set(sorted(values, key=lambda rid: values[rid][0])[:16])
        requests[name] = (set(values), initial)
        row = values[key]
        arms[name] = {
            "formal_metrics": expected["formal_metrics"],
            "slowest_prior_refill": {"submit_s":row[0]-first, "ttft_s":row[1]-row[0],
                                      "first_s":row[1]-first, "last_s":row[-1]-first},
            "first_wave_ttft_mean_s": mean(values[rid][1]-values[rid][0] for rid in sorted(initial)),
            "refill_ttft_mean_s": mean(values[rid][1]-values[rid][0] for rid in sorted(values.keys()-initial)),
            "route_feasibility": bounds(stage, expected, key, formal, load_times),
        }
    assert requests["baseline"] == requests["refill_capacity"]
    return {
        "scope":"Exact frozen-client input match and qualified end-to-end results. Server route assignments use the indicated clock-skew bounds.",
        "paired_formal_sha256":sha256(pair.read_bytes()).hexdigest(),
        "prior_identity_sha256":sha256(identity.read_bytes()).hexdigest(),
        "target_request_sha256":key,
        "formal_route_reasons":summary["route_reason_counts"],
        "first_wave_route_reasons":summary["first_wave_route_reason_counts"],
        **arms,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "pair", "identity", "formal_reader", "timeline_reader", "route_bounds"):
        cli.add_argument(arg, type=Path)
    print(json.dumps(compare(**vars(cli.parse_args())), indent=2))
