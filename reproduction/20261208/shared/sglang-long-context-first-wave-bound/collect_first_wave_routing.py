"""Export the first-wave router timing from the two selected formal runs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


EXPECTED = {
    131072: ("d12619dd84ebb7c6698d9181bbf905f7be1389aae9b590f99a4fed05b366d9f2",
             "16da277308f894c62ae7ee76f6abdae5f56e933a400ac964d50bb2fc3bf93f3a"),
    262144: ("1396e2c88ed356d927cd3a8e623c80f1f507c08e9573b9d70b0be1e1889352e8",
             "d753425be9c2502552d07d7cdab848fafb4a209d0488c5e53847e433ce016c13"),
}


def collect(stage, expected=None):
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    accepted = receipt.read_bytes()
    routing = (stage / "runtime/refill_route_audit.jsonl").read_bytes()
    phase, = (p for p in json.loads(accepted)["phase_checks"] if p["phase"] == "formal")
    context = phase["input_tokens"]
    digests = sha256(accepted).hexdigest(), sha256(routing).hexdigest()
    assert digests == (EXPECTED[context] if expected is None else expected)
    assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
    clock = phase["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    begin, end = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
    events = [row for row in map(json.loads, routing.splitlines()) if begin <= row["wall"] <= end]
    assert len(events) == len({row["rid"] for row in events}) == 32
    events.sort(key=lambda row: row["wall"])
    counts = Counter(row["selected"] for row in events[:16])
    assert counts == {dp: 4 for dp in range(4)}
    return {"input_tokens": context, "accepted_sha256": digests[0], "router_log_sha256": digests[1],
            "details_sha256": phase["details_sha256"], "first_request_wall_s": begin,
            "first_16_routes_offset_s": [row["wall"] - begin for row in events[:16]],
            "next_route_offset_s": events[16]["wall"] - begin, "client_wall_s": end - begin,
            "routes_per_dp_in_first_wave": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", type=Path, nargs=2)
    args = parser.parse_args()
    print(json.dumps([collect(stage) for stage in args.stages], indent=2))
