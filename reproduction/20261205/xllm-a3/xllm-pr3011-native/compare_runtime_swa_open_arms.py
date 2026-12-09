"""Compare qualified enabled-arm timings across the static and runtime SWA trials."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median


def read(run, independent, loader, reader):
    path = run / "aisbench/formal_32768_validated.json"
    raw = path.read_bytes()
    receipt = json.loads(raw)
    run_receipt = json.loads(independent.read_bytes())
    phase = next(p for p in run_receipt["phases"] if p["input_tokens"] == 32768 and p["phase"] == "formal")
    request = receipt["request"]
    if (request["input_tokens"], request["successful"], request["output_tokens"], request["max_concurrency"]) != (
        32768, 32, 1024, 16
    ):
        raise ValueError("The formal load differs from cold32K C16")
    if not (receipt["steady_activity_passed"] and request["exact_actual_inputs_match_shared_dataset"]
            and receipt["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]):
        raise ValueError("The compared phase is not qualified")
    if phase["accepted_request_receipt_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The independent receipt does not match the formal phase")
    rows = reader(run / "aisbench", request, loader)
    return rows, phase


def spans(rows):
    events = []
    for t in rows.values():
        events.extend(((t[0], 1, 0), (t[1], -1, 1), (t[-1], 0, -1)))
    events.sort()
    last = events[0][0]
    waiting = streaming = 0
    result = dict(waiting_only=0.0, mixed=0.0, streaming_only=0.0, idle=0.0)
    for stamp, w, s in events:
        label = "mixed" if waiting and streaming else (
            "waiting_only" if waiting else "streaming_only" if streaming else "idle"
        )
        result[label] += stamp - last
        waiting += w
        streaming += s
        last = stamp
    return result


def compare(static, static_sqlite, runtime, runtime_sqlite, stream_tools, timeline):
    loader = run_path(str(timeline))["load_times"]
    reader = run_path(str(stream_tools))["read_streams"]
    old, static_phase = read(static, static_sqlite, loader, reader)
    new, runtime_phase = read(runtime, runtime_sqlite, loader, reader)
    if old.keys() != new.keys() or len(old) != 32:
        raise ValueError("Different requests under the two enabled arms")
    a_order, b_order = (sorted(row, key=lambda k: row[k][0]) for row in (old, new))
    first = set(a_order[:16]) & set(b_order[:16])
    a0, b0 = old[a_order[0]][0], new[b_order[0]][0]
    old_spans, new_spans = spans(old), spans(new)
    return {
        "scope": (
            "Same host and exact cold32K inputs with Prefill spread enabled. The static and runtime "
            "arms also use different KV budgets and compiler seeds, so this comparison does not isolate SWA."
        ),
        "static_swa": static_phase,
        "runtime_swa": runtime_phase,
        "static_client_wall_by_phase_s": old_spans,
        "runtime_client_wall_by_phase_s": new_spans,
        "runtime_minus_static_client_wall_by_phase_s": {key: new_spans[key] - val for key, val in old_spans.items()},
        "same_initial_requests": len(first),
        "initial_ttft_delta_median_s": (
            median((new[k][1] - new[k][0]) - (old[k][1] - old[k][0]) for k in first) if first else None
        ),
        "refill_submission_delta_median_s": median((new[k][0] - b0) - (old[k][0] - a0) for k in a_order[16:]),
        "post_first_delta_median_s": median((new[k][-1] - new[k][1]) - (old[k][-1] - old[k][1]) for k in old),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("static", "static_sqlite", "runtime", "runtime_sqlite", "stream_tools", "timeline"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
