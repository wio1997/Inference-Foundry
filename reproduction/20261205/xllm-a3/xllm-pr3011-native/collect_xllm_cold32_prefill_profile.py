"""Capture an xLLM cold 32K first wave before the first-token plateaus."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import threading
import time

import collect_xllm_decode_profile as client


DATASET_SHA = "996f6296016c9736c87d4cd76c659a973fde0ac469fc3142ad4df9a291d63c2e"
ENGINE_SHA = "4c653544d82250a2e9e0ad3d6fec02166812dc33a224e4680def2c4b2816b675"


def capture(run, dataset, duration):
    _, rank_argv_sha256 = client.launch_contract(run)
    if (run / "scheduler-engine.sha256").read_text().strip() != ENGINE_SHA:
        raise ValueError("The serving process did not load the qualified trace engine")

    raw = dataset.read_bytes()
    if sha256(raw).hexdigest() != DATASET_SHA:
        raise ValueError("Expected the frozen cold 32K input file")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != client.RANKS or any(r["input_tokens"] != client.INPUT_TOKENS for r in rows):
        raise ValueError("Expected 16 cold requests of exactly 32768 tokens")
    if len({r["question"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct cold requests")

    baseline = client.counters()
    if Decimal(baseline["num_concurrent_requests"]) != 0:
        raise ValueError("Wait for the diagnostic smoke requests to finish")

    client.OUTPUT_LIMIT = 1024
    streams = [{} for _ in rows]
    stop = threading.Event()
    pool = ThreadPoolExecutor(max_workers=client.RANKS)
    result = {
        "scope": "NPU diagnostic for a cold 32K C16 first wave without refills. Excluded from AISBench scoring.",
        "engine_sha256": ENGINE_SHA,
        "rank_argv_sha256": rank_argv_sha256,
        "dataset_sha256": DATASET_SHA,
        "capture_seconds_requested": duration,
        "before": baseline,
        "samples": [],
    }

    try:
        # Activate while idle, before the profiler API's device synchronization
        # can block a tracked Prefill computation.
        with client.request("/start_profile", {}, timeout=120) as response:
            result["start_http_status"] = response.status
        if result["start_http_status"] != 200:
            raise RuntimeError("Unexpected profiler start response")
        try:
            start = time.monotonic()
            result["release_monotonic_seconds"] = start
            result["release_wall_epoch_seconds"] = time.time()
            for row, stream in zip(rows, streams):
                pool.submit(client.watch_completion, row, stream, stop, 180)
            for offset in range(1, duration + 1):
                time.sleep(max(0, start + offset - time.monotonic()))
                sample = client.counters()
                if Decimal(sample["prefix_cache_hit_tokens_total"]) != Decimal(baseline["prefix_cache_hit_tokens_total"]):
                    raise ValueError("The cold cohort incurred a prefix cache hit")
                result["samples"].append({
                    "elapsed_s": time.monotonic() - start,
                    "streams_with_first_text": sum("first_text_monotonic" in s for s in streams),
                    "streams_finished": sum("finished_monotonic" in s for s in streams),
                    "counters": sample,
                })
        finally:
            with client.request("/stop_profile", {}, timeout=180) as response:
                result["stop_http_status"] = response.status
            if result["stop_http_status"] != 200:
                raise RuntimeError("Unexpected profiler stop response")

        if max(Decimal(s["counters"]["num_concurrent_requests"]) for s in result["samples"]) != client.RANKS:
            raise ValueError("Full C16 was not observed during capture")
        if all(s["streams_with_first_text"] == client.RANKS for s in result["samples"]):
            raise ValueError("No first-token waiting was observed during capture")
        if any("error" in stream for stream in streams):
            raise ValueError("At least one cohort stream returned an error")
        if not any(p.is_file() and p.stat().st_size for p in (run / "profile").rglob("*")):
            raise FileNotFoundError("The profiler did not write data")
        result["capture_succeeded"] = True
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        result["streams"] = [dict(stream) for stream in streams]
        (run / "cold32-prefill-profile-capture.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--capture-seconds", type=int, choices=range(1, 21), default=16)
    args = cli.parse_args()
    capture(args.run.resolve(strict=True), args.dataset.resolve(strict=True), args.capture_seconds)
