"""Join selected and slot-vote DeepInfer runs to their cold32K decode tails."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from os.path import commonprefix
from pathlib import Path
import re
from runpy import run_path
from statistics import median

FORMAL = {
    "selected": "642fc3c9fddc9da883a84eaa747707009101105736c13f033742d57b20a7b836",
    "vote_off": "8c6414d324c403523fcbf20311291043971bc728619dd4642e7e469153e8d641",
    "vote_on": "a14b4afc429a568def826bd29ff670667697862eb5c9179c72db9a483399ab10",
}
FIXED = "3ea9e948ee0ef2e9e90e20c3e7c17b93d4bf0e842922b7285b0e102d2a6b6087"
LEADERS = (0, 4, 8, 12)
LOG = re.compile(r"\[INFO (\d\d-\d\d \d\d:\d\d:\d\d) stats_logger\.py:\d+\] "
                 r"RANK (\d+), GPU \d+, step (\d+), \[(stats|cpu|cuda)\] \((.*)\)")


def decode_tail(path, start, finish, timer_fields):
    year = datetime.fromtimestamp(start, timezone.utc).year
    snapshots = {}
    digest = sha256()
    with path.open("rb") as log:
        for raw in log:
            digest.update(raw)
            match = LOG.search(raw.decode(errors="replace"))
            if not match:
                continue
            stamp, rank, step, kind, payload = match.groups()
            rank, step = int(rank), int(step)
            if rank not in LEADERS:
                continue
            wall = datetime.strptime(f"{year}-{stamp}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            row = snapshots.setdefault((rank, step), {"wall": wall})
            if kind == "stats":
                counts = re.search(r"verified_tokens (\d+) \| accepted_tokens (\d+)", payload)
                if counts:
                    row["verified"], row["accepted"] = map(int, counts.groups())
            elif kind == "cpu":
                row["cpu"] = timer_fields(payload, ("engine_step:decode", "engine_step:prefill"))
            else:
                row["cuda"] = timer_fields(payload, ("device_forward", "device_sample"))

    leaders = {}
    for rank in LEADERS:
        qualified = []
        for (logged_rank, step), row in sorted(snapshots.items()):
            if logged_rank != rank or not start + 1 <= row["wall"] <= finish - 1:
                continue
            previous = snapshots.get((rank, step - 100))
            if not previous or previous["wall"] < start + 1:
                continue
            cpu, device = row.get("cpu", {}), row.get("cuda", {})
            if cpu.get("engine_step:decode", {}).get("calls") != 100 or "engine_step:prefill" in cpu:
                continue
            if device.get("device_forward", {}).get("calls") != 100 or "verified" not in row:
                continue
            qualified.append({"end_step": step, "verified_tokens": row["verified"], "accepted_tokens": row["accepted"],
                              "decode_step_mean_ms": cpu["engine_step:decode"]["mean_ms"],
                              "device_forward_mean_ms": device["device_forward"]["mean_ms"]})
        verified = sum(row["verified_tokens"] for row in qualified)
        accepted = sum(row["accepted_tokens"] for row in qualified)
        leaders[rank] = {"samples": qualified, "verified_tokens": verified, "accepted_tokens": accepted,
                         "acceptance_fraction": accepted / verified if verified else None,
                         "decode_step_median_of_sample_means_ms": median(row["decode_step_mean_ms"] for row in qualified)
                         if qualified else None}
    return leaders, digest.hexdigest()


def get_run(root, expected, read_streams, load_times, timer_fields):
    raw = (root / "aisbench/formal_32768_validated.json").read_bytes()
    quality = (root / "fixed-answer-32768.json").read_bytes()
    if sha256(raw).hexdigest() != expected or sha256(quality).hexdigest() != FIXED:
        raise ValueError("Unexpected benchmark phase or fixed-answer receipt")
    receipt = json.loads(raw)
    request, timing = receipt["request"], receipt["timing"]
    if (request["input_tokens"], request["successful"], request["output_tokens"], request["max_concurrency"]) != (32768, 32, 1024, 16):
        raise ValueError("Unexpected cold32K benchmark shape")
    if not (request["exact_actual_inputs_match_shared_dataset"] and receipt["steady_activity_passed"]):
        raise ValueError("Unexpected input identity or steady-state check")
    responses = {}
    streams = read_streams(root / "aisbench", request, load_times, responses)
    origin = min(t[0] for t in streams.values())
    end = max(t[-1] for t in streams.values())
    first_wall, last_wall = (timing[k] for k in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    if abs((end - origin) - (last_wall - first_wall)) > 0.001:
        raise ValueError("Client clock boundaries disagree")
    pure_tail_start = max(t[1] for t in streams.values())
    leaders, digest = decode_tail(root / "engine.log", first_wall + pure_tail_start - origin, last_wall, timer_fields)
    return streams, responses, {
        "last_input_sha256": max(streams, key=lambda k: streams[k][-1]),
        "client_seconds_after_last_first_token": end - pure_tail_start,
        "engine_log_sha256": digest,
        "dp_leader_decode_tail_samples": leaders,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*FORMAL, "stream_tools", "timeline", "timer_tools"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    readers = (run_path(str(a.stream_tools))["read_streams"], run_path(str(a.timeline))["load_times"],
               run_path(str(a.timer_tools))["timer_fields"])
    runs = {name: get_run(getattr(a, name), digest, *readers) for name, digest in FORMAL.items()}
    if any(streams.keys() != runs["selected"][0].keys() for streams, _, _ in runs.values()):
        raise ValueError("The three phases do not cover the same frozen prompts")
    tails = {}
    for key in sorted({meta["last_input_sha256"] for _, _, meta in runs.values()}):
        raw = {name: responses[key] for name, (_, responses, _) in runs.items()}
        pairs = (("selected", "vote_off"), ("selected", "vote_on"), ("vote_off", "vote_on"))
        tails[key] = {
            "identical_generation_text": {f"{x}__{y}": raw[x] == raw[y] for x, y in pairs},
            "common_prefix_characters": {f"{x}__{y}": len(commonprefix((raw[x], raw[y]))) for x, y in pairs},
            "post_first_seconds": {name: streams[key][-1] - streams[key][1] for name, (streams, _, _) in runs.items()},
            "client_stream_gap_count": {name: len(streams[key]) - 2 for name, (streams, _, _) in runs.items()},
        }
    print(json.dumps({
        "scope": "Three qualified cold32K runs. Leader counters cover complete 100-decode-step samples ending inside the client tail after every first token; samples are not request-specific.",
        "formal_validation_sha256": FORMAL,
        "runs": {name: meta for name, (_, _, meta) in runs.items()}, "terminal_input_pairs": tails,
    }, indent=2))
