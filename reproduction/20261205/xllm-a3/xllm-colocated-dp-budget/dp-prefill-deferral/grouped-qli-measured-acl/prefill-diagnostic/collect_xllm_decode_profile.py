"""Collect a short Ascend trace from an isolated xLLM diagnostic service."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import shlex
import threading
import time
import urllib.request


BASE_URL = "http://127.0.0.1:18518"
MODEL = "Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8"
RANKS = 16
INPUT_TOKENS = 32768
OUTPUT_LIMIT = 512
METRICS = (
    "num_processing_tokens_total_prompt",
    "num_concurrent_requests",
    "speculative_num_drafts_total",
    "prefix_cache_hit_tokens_total",
)


def request(endpoint, payload=None, timeout=10):
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE_URL + endpoint, data=data, headers=headers)
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)


def counters():
    with request("/vars/" + ",".join(METRICS) + "?console=1") as response:
        fields = dict(line.split(":", 1) for line in response.read().decode().splitlines() if ":" in line)
    return {name.strip(): value.strip() for name, value in fields.items() if name.strip() in METRICS}


def launch_contract(run):
    if not (run / "smoke-passed").is_file() or (run / "aisbench").exists():
        raise ValueError("Expected a smoke-verified diagnostic run without an AISBench campaign")
    flags = ("--enable_online_profile=true", "--profile_backend=ascend", f"--profile_dir={run / 'profile'}")
    engine = (run / "build.sha256").read_text().split()[0]
    args = []
    for rank in range(RANKS):
        raw = (run / f"rank-{rank}.argv").read_bytes()
        argv = shlex.split(raw.decode())
        if not set(flags + ("--num_speculative_tokens=4", f"--node_rank={rank}")).issubset(argv):
            raise ValueError(f"Rank {rank} does not use the requested diagnostic flags")
        args.append(hashlib.sha256(raw).hexdigest())
    return engine, args


def watch_completion(row, result, cancelled, timeout):
    try:
        payload = {
            "model": MODEL, "prompt": row["question"], "temperature": 0,
            "max_tokens": OUTPUT_LIMIT, "min_tokens": OUTPUT_LIMIT, "ignore_eos": True,
            "stream": True,
        }
        with request("/v1/completions", payload, timeout=timeout) as response:
            for line in response:
                if cancelled.is_set():
                    return
                if not line.startswith(b"data:"):
                    continue
                event = line[5:].strip()
                if event == b"[DONE]":
                    return
                parsed = json.loads(event)
                if parsed.get("error"):
                    raise ValueError("The completion stream returned an error")
                if any(choice.get("text") for choice in parsed.get("choices", [])):
                    result.setdefault("first_text_monotonic", time.monotonic())
    except (OSError, ValueError) as error:
        result["error"] = type(error).__name__
    finally:
        result["finished_monotonic"] = time.monotonic()


def active_decode(before, now, streams):
    if not all("first_text_monotonic" in entry and "finished_monotonic" not in entry for entry in streams):
        return False
    if Decimal(now["num_concurrent_requests"]) != RANKS:
        return False
    if Decimal(now["prefix_cache_hit_tokens_total"]) != Decimal(before["prefix_cache_hit_tokens_total"]):
        return False
    prompt_before = Decimal(before["num_processing_tokens_total_prompt"])
    prompt_now = Decimal(now["num_processing_tokens_total_prompt"])
    rounding = sum(max(Decimal(0), Decimal(10) ** v.as_tuple().exponent / 2)
                   for v in (prompt_before, prompt_now) if v.as_tuple().exponent > 0)
    return abs(prompt_now - prompt_before - RANKS * INPUT_TOKENS) <= rounding


def capture(run, dataset, count_timeout, seconds):
    engine, arg_digests = launch_contract(run)
    raw = dataset.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != RANKS or any(row["input_tokens"] != INPUT_TOKENS for row in rows):
        raise ValueError("Expected all 16 frozen cold 32K prompts")
    if len({row["request_id"] for row in rows}) != RANKS or len({row["question"] for row in rows}) != RANKS:
        raise ValueError("The prompts and request IDs must be unique")
    result = {
        "scope": "Diagnostic Ascend profile. Excluded from AISBench scoring.",
        "engine_sha256": engine,
        "rank_argv_sha256": arg_digests,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "streams": [{"request_id": row["request_id"]} for row in rows],
        "samples": [],
    }
    before = counters()
    if Decimal(before["num_concurrent_requests"]) != 0:
        raise ValueError("The diagnostic service already has active requests")
    result["before"] = before
    cancelled = threading.Event()
    pool = ThreadPoolExecutor(max_workers=RANKS)
    # Shutdown is bounded by the serving wrapper, which stops its owned container.
    for row, stream in zip(rows, result["streams"]):
        pool.submit(watch_completion, row, stream, cancelled, count_timeout)
    try:
        deadline = time.monotonic() + count_timeout
        while time.monotonic() < deadline:
            current = counters()
            if active_decode(before, current, result["streams"]):
                result["before_start"] = current
                break
            if any("finished_monotonic" in stream for stream in result["streams"]):
                raise RuntimeError("A stream finished before all 16 requests reached decode")
            time.sleep(2)
        else:
            raise TimeoutError("A full-concurrency cold decode window was not observed")
        try:
            with request("/start_profile", {}, timeout=120) as response:
                result["start_http_status"] = response.status
            for _ in range(seconds):
                observed = counters()
                result["samples"].append(observed)
                if not active_decode(before, observed, result["streams"]):
                    raise RuntimeError("The diagnostic stream cohort changed during capture")
                time.sleep(1)
            result["after_capture"] = counters()
            if not active_decode(before, result["after_capture"], result["streams"]):
                raise RuntimeError("The diagnostic stream cohort changed before stop")
            if Decimal(result["after_capture"]["speculative_num_drafts_total"]) <= Decimal(current["speculative_num_drafts_total"]):
                raise RuntimeError("No rank-zero speculative work was observed")
        finally:
            with request("/stop_profile", {}, timeout=180) as response:
                result["stop_http_status"] = response.status
        result["capture_succeeded"] = True
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        result["capture_succeeded"] = False
        result["failure"] = str(error)
        raise
    finally:
        cancelled.set()
        pool.shutdown(wait=False, cancel_futures=True)
        result["streams"] = [dict(stream) for stream in result["streams"]]
        (run / "decode-profile-capture.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--wait-seconds", type=int, default=2700)
    cli.add_argument("--capture-seconds", type=int, default=8, choices=range(1, 13))
    args = cli.parse_args()
    capture(args.run.resolve(strict=True), args.dataset.resolve(strict=True), args.wait_seconds, args.capture_seconds)
