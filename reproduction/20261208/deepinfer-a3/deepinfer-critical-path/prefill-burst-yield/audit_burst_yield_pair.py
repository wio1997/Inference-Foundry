"""Evaluate a same-build DeepInfer Prefill yield pair using the original receipts."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from runpy import run_path
from statistics import median
from time import monotonic, sleep

PROFILE = 262144
FIXED = "de95a97ae3dd720967aaa22c0742bfbc99ccaf8433c73fe16df116fd51ea533b"
ENGINE = "6120bf6efb775b0f75f5ce3fcce6816ca7772ca8b95957e6b978059fb228ca84"
BASELINE = 68.96130805670063
VLLM = 80.05904708303996


def arm(run, sqlite, tools):
    stream_reader, stream_clock, measure, snapshot, sampled, log_pattern = tools
    native_path = run / f"aisbench/formal_{PROFILE}_validated.json"
    raw = native_path.read_bytes()
    item = json.loads(raw)
    req, timing = (item[k] for k in ("request", "timing"))
    if (req["input_tokens"], req["successful"], req["output_tokens"], req["max_concurrency"]) != (PROFILE, 32, 1024, 16) or not (
        item["steady_activity_passed"] and req["exact_actual_inputs_match_shared_dataset"]
    ):
        raise ValueError("The native receipt does not qualify for the frozen cold256K contract")
    fixed = sha256((run / f"fixed-answer-{PROFILE}.json").read_bytes()).hexdigest()
    if fixed != FIXED:
        raise ValueError("The fixed answer receipt changed")
    independent = json.loads(sqlite.read_bytes())
    warm, formal = (next(row for row in independent["phases"] if row["phase"] == tag) for tag in ("warmup", "formal"))
    for row, count in ((warm, 16), (formal, 32)):
        if (row["input_tokens"], row["valid_requests"], row["peak_client_concurrency"], row["output_tokens_per_request"]) != (
            PROFILE, count, 16, 1024
        ) or row["steady_activity"]["observed_activity"]:
            raise ValueError("The independent audit lacks a qualified phase")
    if formal["accepted_request_receipt_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The independent audit does not bind this formal window")
    streams = stream_reader(native_path.parent, req, stream_clock)
    gaps = measure(list(streams.values()), VLLM)
    if abs(gaps["formal_output_tps"] - formal["output_tokens_per_s"]) > 0.000001:
        raise ValueError("The client timings do not reproduce the audited score")
    start, end = (timing[k] for k in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    rows, engine_log_sha = snapshot(run / "engine.log", datetime.fromtimestamp(start, timezone.utc).year, log_pattern)
    windows = sampled(rows, start, end)
    pure = [w for w in windows if all(counters.get("engine_step:prefill", {}).get("calls") == 100
                                     and "engine_step:decode" not in counters for counters in w["leaders"].values())]
    return streams, {"formal_receipt_sha256": sha256(raw).hexdigest(), "engine_log_sha256": engine_log_sha,
                     "output_tps": formal["output_tokens_per_s"], "latency_ms": formal["latency_ms"],
                     "qualified_windows": len(windows), "pure_prefill_windows": pure,
                     "largest_global_gaps": gaps["largest_global_gaps"], "fixed_answer_sha256": fixed}


def compare(job, stream_tools, timeline, gap_tools, scheduler_tools, cadence_tools):
    if (job / "pair.exit").read_text().strip() != "0":
        raise ValueError("The pair did not complete")
    scheduler = run_path(str(scheduler_tools))
    tools = (
        run_path(str(stream_tools))["read_streams"], run_path(str(timeline))["load_times"],
        run_path(str(gap_tools))["measure"], scheduler["snapshots"], scheduler["sampled_windows"],
        run_path(str(cadence_tools))["LOG"])
    data, metrics = {}, {}
    for limit in (0, 16):
        proof = json.loads((job / f"arm-{limit}-runtime.json").read_bytes())
        if proof != dict(sha256=ENGINE, min_ready=0, slot_vote=True, any=8, regular=70,
                         max_consecutive_prefill_steps=limit):
            raise ValueError("The arms did not load the same verified engine and intended burst settings")
        run = Path((job / f"arm-{limit}/active-run.path").read_text().strip()).resolve(strict=True)
        data[limit], metrics[limit] = arm(run, job / f"arm-{limit}-sqlite.json", tools)
    if data[0].keys() != data[16].keys():
        raise ValueError("The two stages used different frozen client inputs")
    early = {n: set(sorted(data[n], key=lambda k: data[n][k][0])[:16]) for n in (0, 16)}
    return {"scope": "Same approved engine build, cold256K control and 16-step candidate. Complete 100-step timer windows are sampled, not a per-step scheduler trace.",
            "selected_tps": BASELINE, "vllm_tps": VLLM, "matched_inputs": len(data[0]),
            "same_initial_wave_count": len(early[0] & early[16]),
            "candidate_minus_reference_median_post_first_seconds": median(
                (data[16][k][-1] - data[16][k][1]) - (data[0][k][-1] - data[0][k][1]) for k in data[0]),
            "arms": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "stream_tools", "timeline", "gap_tools", "scheduler_tools", "cadence_tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--wait", action="store_true", help="Wait for the scheduled formal pair before the CPU audit.")
    args = vars(parser.parse_args())
    if args.pop("wait"):
        deadline = monotonic() + 21600
        job = args["job"]
        terminal = job / "pair.exit"
        pid = int((job / "pair.pid").read_text())
        while not terminal.is_file():
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                if terminal.is_file():
                    break
                raise
            if monotonic() >= deadline:
                raise TimeoutError("The formal pair did not reach a recorded terminal state")
            sleep(30)
    print(json.dumps(compare(**args), indent=2))
