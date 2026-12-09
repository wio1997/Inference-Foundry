"""Pick one real cold32K stream that spans the measured longest client gap."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

RID = "cold32-owner-gap-target-01"


def input_shape(stored):
    if not isinstance(stored, str):
        return "json_value", type(stored).__name__
    for format_name, decode in (("json_string", json.loads), ("literal_string", ast.literal_eval)):
        try:
            return format_name, type(decode(stored)).__name__
        except (ValueError, SyntaxError):
            continue
    return "plain_string", "str"


def select(accepted, audit, stream_tools, timeline):
    r = json.loads(accepted.read_bytes())
    phase, = (p for p in r["phase_checks"] if p["input_tokens"] == 32768 and p["phase"] == "formal")
    result = json.loads(audit.read_bytes())["owner_counts"]
    read = run_path(str(stream_tools))["read_streams"]
    load = run_path(str(timeline))["load_times"]
    if result["accepted_receipt_sha256"] != sha256(accepted.read_bytes()).hexdigest():
        raise ValueError("Gap analysis describes a different formal run")
    streams = read(accepted.parent, phase, load)
    origin = min(times[0] for times in streams.values())
    gap = result["largest_global_gaps"][0]
    left, right = (origin + gap[key] for key in ("from_seconds", "to_seconds"))
    active = {key: t for key, t in streams.items() if t[1] <= left and t[-1] >= right}
    initial = set(sorted(streams, key=lambda key: streams[key][0])[:16])

    def distance(key):
        frames = streams[key][1:]
        return (left - max(t for t in frames if t <= left)) + (min(t for t in frames if t >= right) - right)

    target = min(active.keys() & initial, key=lambda key: (distance(key), key))
    with (accepted.parent / phase["details"]).open() as source:
        for line in source:
            saved = json.loads(line)["input"]
            if sha256(json.dumps(saved, ensure_ascii=False, sort_keys=True).encode()).hexdigest() == target:
                format_name, decoded_type = input_shape(saved)
                break
        else:
            raise ValueError("Trace target is missing from the accepted payloads")
    return {"target_request_id": RID, "input_sha256": target,
            "measurement_receipt_sha256": result["accepted_receipt_sha256"],
            "target_is_in_initial_wave": True, "interrupt_seconds": right - left,
            "gap_from_client_start": gap["from_seconds"], "producing_streams_spanning_gap": len(active),
            "source_receipt_input_encoding": format_name, "decoded_value_type": decoded_type}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "audit", "stream_tools", "timeline"):
        parser.add_argument(name, type=Path)
    print(json.dumps(select(**vars(parser.parse_args())), indent=2))
