"""Compare qualified cold32K DeepInfer runs that toggle native free-slot voting."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

ENGINE = "c399830e166b837429d56d0f76cb6b4831bb8ec37205f0d19d8a98113e22b7b3"
PROFILE = 32768


def phases(formal):
    event = defaultdict(lambda: [0, 0])
    for request in formal["timestamps_s"]:
        start, first, end = (request[k] for k in ("start", "first_token", "end"))
        if not start <= first <= end:
            raise ValueError("Unexpected request boundaries")
        event[start][0] += 1
        event[first][0] -= 1
        event[first][1] += 1
        event[end][1] -= 1
    seconds = dict(idle=0.0, pre_first_only=0.0, stream_only=0.0, mixed=0.0)
    states = (("idle", "stream_only"), ("pre_first_only", "mixed"))
    previous = min(event)
    waiting = streaming = 0
    for now, (wait_delta, stream_delta) in sorted(event.items()):
        seconds[states[waiting > 0][streaming > 0]] += now - previous
        waiting += wait_delta
        streaming += stream_delta
        if min(waiting, streaming) < 0 or waiting + streaming > 16:
            raise ValueError("Unexpected count of concurrent client requests")
        previous = now
    if waiting or streaming or not isclose(sum(seconds.values()), formal["client_duration_s"], abs_tol=0.001):
        raise ValueError("Client phase breakdown does not cover the formal window")
    return seconds


def read_arm(sqlite_receipt, native, runtime, expected_vote):
    independent_bytes = sqlite_receipt.read_bytes()
    arm = json.loads(independent_bytes)
    usage = json.loads(runtime.read_bytes())
    if usage != dict(sha256=ENGINE, min_ready=0, slot_vote=expected_vote, any=4, regular=70):
        raise ValueError("Expected the same native extension and ANY4 for both arms")
    warmup, formal = arm["phases"]
    for phase, name, count in ((warmup, "warmup", 16), (formal, "formal", 32)):
        shape = tuple(phase[k] for k in ("phase", "input_tokens", "valid_requests",
                                        "output_tokens_per_request", "peak_client_concurrency"))
        if shape != (name, PROFILE, count, 1024, 16) or phase["steady_activity"]["observed_activity"]:
            raise ValueError("The benchmark shape or steady-state checks differ")
    native_bytes = native.read_bytes()
    native_digest = sha256(native_bytes).hexdigest()
    phase = json.loads(native_bytes)
    if (native_digest != formal["accepted_request_receipt_sha256"] or not phase["steady_activity_passed"]
            or not phase["request"]["exact_actual_inputs_match_shared_dataset"]):
        raise ValueError("Independent SQLite audit does not match the exact native input receipt")
    quality, = arm["fixed_answer_quality"]
    if (quality["input_tokens"], quality["fixed_answer_exact"], quality["short_positive_controls_exact"]) != (PROFILE, 16, 2):
        raise ValueError("Fixed answers did not pass the cold32K contract")
    return {
        "sqlite_sha256": sha256(independent_bytes).hexdigest(),
        "native_formal_sha256": native_digest,
        "output_tps": formal["output_tokens_per_s"],
        "client_duration_s": formal["client_duration_s"],
        "latency_ms": formal["latency_ms"],
        "client_state_s": phases(formal),
        "fixed_answer_quality": quality,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("off_sqlite", "off_native", "off_runtime", "on_sqlite", "on_native", "on_runtime"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    off = read_arm(args.off_sqlite, args.off_native, args.off_runtime, False)
    on = read_arm(args.on_sqlite, args.on_native, args.on_runtime, True)
    if off["fixed_answer_quality"] != on["fixed_answer_quality"]:
        raise ValueError("Paired fixed-answer receipts differ")
    result = {
        "scope": "One sequential pair on the same Ascend A3 host. Both arms use the same native build and fixed cold32K workload.",
        "off": off,
        "on": on,
        "on_tps_relative_change": on["output_tps"] / off["output_tps"] - 1,
        "on_minus_off_client_state_s": {k: on["client_state_s"][k] - v for k, v in off["client_state_s"].items()},
        "current_selected_tps": 267.04396238455536,
        "same_host_vllm_tps": 367.7457,
    }
    print(json.dumps(result, indent=2))
