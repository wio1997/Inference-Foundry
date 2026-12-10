"""Check the admitted router against every recorded decision in the trial."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace


def verify(audit, accepted, original_router):
    source = audit.read_bytes()
    declared = accepted.read_bytes()
    router = run_path(str(original_router))["RefillRouter"]()
    observed_reasons = Counter()
    scored = {}
    mismatches = []
    windows = {phase["phase"]:phase["SQLite_timestamp_contract"]
               for phase in json.loads(declared)["phase_checks"]}
    for i, row in enumerate(map(json.loads,source.splitlines()),1):
        loads = [SimpleNamespace(dp_rank=x["dp"],timestamp=x["timestamp"],num_running_reqs=x["running"],
                                 num_waiting_reqs=x["waiting"],max_running_requests=x["max_running"])
                 for x in row["scheduler_loads"]]
        actual=(row["selected"],row["cycle_fallback"],row["reason"])
        wall=row["wall"]
        replayed=router.pick(row["preferred"],range(4),loads,wall)
        observed_reasons[row["reason"]] += 1
        phase=next((phase for phase,stamp in windows.items()
                    if stamp["SQLite_first_request_wall"] <= wall <= stamp["SQLite_last_request_wall"]),None)
        if phase:
            scored.setdefault(phase,Counter())[row["reason"]]+=1
        if replayed != actual:
            mismatches.append({"row":i,"phase":phase,"observed":actual,"replay":replayed})
    return {
        "scope":"Old router replay of every retained route with the actual candidate snapshots.",
        "route_sha256":sha256(source).hexdigest(),
        "original_router_sha256":sha256(original_router.read_bytes()).hexdigest(),
        "accepted_phases_sha256":sha256(declared).hexdigest(),
        "all_route_reasons":dict(observed_reasons),
        "scored_route_reasons":{phase:dict(counts) for phase,counts in scored.items()},
        "mismatches":mismatches,
    }


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("audit","accepted","original_router"):
        cli.add_argument(name,type=Path)
    print(json.dumps(verify(**vars(cli.parse_args())),indent=2))
