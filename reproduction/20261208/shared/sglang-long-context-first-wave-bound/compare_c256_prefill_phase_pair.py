"""Compare the two same-prefix TP4 device windows after offline export."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


GEOMETRY = ("tp_rank", "attn_dp_rank", "request_input_tokens", "input_prefix_tokens",
            "local_query_rows", "global_num_tokens")


def summarize(result, raw):
    capture = result["capture"]
    return {"source_sha256": sha256(raw).hexdigest(), "step": capture["native_step"],
            "locally_running_requests": capture["locally_running_requests"],
            "host_marker_ms": (capture["end_monotonic_ns"] - capture["start_monotonic_ns"]) / 1e6,
            "device_activity_union_ms": result["recorded_activity_union_us"] / 1e3,
            "client_window": result["client_window"]}


def compare(pure, mixed):
    left, right = pure.read_bytes(), mixed.read_bytes()
    a, b = json.loads(left), json.loads(right)
    x, y = a["capture"], b["capture"]
    assert all(x[field] == y[field] for field in GEOMETRY)
    assert (x["tp_rank"], x["attn_dp_rank"], x["request_input_tokens"], x["input_prefix_tokens"],
            x["local_query_rows"]) == (4, 1, 262144, 131072, 8192)
    assert set(x["global_num_tokens"]) == {8192}
    assert (x["locally_running_requests"], y["locally_running_requests"]) == (0, 1)
    assert x["native_step"] < y["native_step"] and x["end_monotonic_ns"] < y["start_monotonic_ns"]
    assert all(row["profiler_stopped"] and row["marker_closed"] for row in (x, y))
    (l, r) = (item["client_window"] for item in (a, b))
    same_phase = bool(l and r and l["phase"] == r["phase"]
                      and l.get("phase_details_sha256", l["phase_source_sha256"])
                      == r.get("phase_details_sha256", r["phase_source_sha256"]))
    phases = [summarize(a, left), summarize(b, right)]
    phase_fields = ("host_marker_ms", "device_activity_union_ms")
    differences = {field: phases[1][field] - phases[0][field] for field in phase_fields}
    ops = [{(item["class"], item["operator"]): item["exclusive_us"] / 1000
            for item in row["exclusive_operators_us"]} for row in (a, b)]
    op_deltas = []
    for component, operator in ops[0].keys() | ops[1].keys():
        old, new = (v.get((component, operator), 0.0) for v in ops)
        op_deltas.append({"activity_class": component, "operator": operator,
                          "pure_ms": old, "mixed_ms": new, "mixed_minus_pure_ms": new - old})
    op_deltas.sort(key=lambda row: (-abs(row["mixed_minus_pure_ms"]), row["operator"], row["activity_class"]))
    return {"scope": "One TP4 step per local workload state, same prefix and geometry. CPU markers and device activity union are distinct durations; their difference is not a CPU attribution.",
            "geometry": {field: x[field] for field in GEOMETRY}, "same_client_phase": same_phase,
            "pure": phases[0], "mixed": phases[1], "mixed_minus_pure": differences,
            "largest_exclusive_operator_changes": op_deltas[:12]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pure", type=Path)
    parser.add_argument("mixed", type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
