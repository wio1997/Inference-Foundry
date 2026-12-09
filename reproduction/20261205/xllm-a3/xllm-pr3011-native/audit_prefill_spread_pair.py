"""Compare xLLM policy arms on matching frozen inputs and a fixed KV budget."""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import median

SPREAD = re.compile(
    r"^I(\d{8} \d\d:\d\d:\d\d\.\d+).*\[spread_new_prefills\] from=(\d+) to=(\d+)"
)
PROFILE = 32768


def load_run(job, arm, reader, load_times):
    run = Path((job / f"arm-{arm}-run.path").read_text().strip()).resolve(strict=True)
    native_source = run / "aisbench/formal_32768_validated.json"
    accepted_source = job / f"arm-{arm}-sqlite.json"
    raw = native_source.read_bytes()
    accepted_raw = accepted_source.read_bytes()
    native, accepted = json.loads(raw), json.loads(accepted_raw)
    qualification = next(row for row in accepted["phases"] if row["phase"] == "formal")
    if qualification["accepted_request_receipt_sha256"] != sha256(raw).hexdigest():
        raise ValueError("Native receipt differs from independently qualified phase")
    phase = native["request"]
    expected = (PROFILE, "formal", 32, 1024, 16)
    actual = (phase["input_tokens"], phase["phase"], phase["successful"], phase["output_tokens"],
              phase["max_concurrency"])
    if actual != expected or not (
        native["steady_activity_passed"] and phase["exact_actual_inputs_match_shared_dataset"]
        and native["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
    ):
        raise ValueError("The accepted phase does not meet the paired contract")
    for rank in range(16):
        argv = (run / f"rank-{rank}.argv").read_text()
        if "5905580032" not in argv:
            raise ValueError(f"Different KV budget for rank {rank}")

    clock = native["timing"]
    start, end = clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"]
    engine_log = run / "rank-0.log"
    local_tz = timezone(timedelta(hours=8))
    events = []
    for line in engine_log.open(errors="replace"):
        match = SPREAD.search(line)
        if match:
            at = datetime.strptime(match[1], "%Y%m%d %H:%M:%S.%f").replace(tzinfo=local_tz).timestamp()
            if start <= at <= end:
                events.append({"seconds_into_formal": at - start, "from": int(match[2]), "to": int(match[3])})
    if not arm and events:
        raise ValueError("The disabled formal window used Prefill spreading")

    rejected = []
    for path in sorted((run / "aisbench/compile_flagged_attempts").glob("formal_32768_try*/*_validated.json")):
        raw_rejected = path.read_bytes()
        receipt = json.loads(raw_rejected)
        rejected.append({
            "receipt_sha256": sha256(raw_rejected).hexdigest(),
            "changed_compile_artifacts": len(receipt.get("changed_compile_artifacts", [])),
            "compile_markers": len(receipt.get("compile_markers", [])),
        })
    streams = reader(run / "aisbench", phase, load_times)
    return streams, {
        "formal": qualification,
        "fixed_answer_quality": accepted["fixed_answer_quality"],
        "formal_sqlite_sha256": sha256(accepted_raw).hexdigest(),
        "rank_zero_sampled_prefill_routes": events,
        "compile_affected_formal_attempts": rejected,
    }


def compare(job, stream_tools, timing_tools):
    if (job / "pair.exit").read_text().strip() != "0":
        raise ValueError("Both arms must finish successfully")
    read_streams = run_path(str(stream_tools))["read_streams"]
    load_times = run_path(str(timing_tools))["load_times"]
    off, off_metadata = load_run(job, 0, read_streams, load_times)
    on, on_metadata = load_run(job, 1, read_streams, load_times)
    if off.keys() != on.keys() or len(off) != 32:
        raise ValueError("Different frozen input populations")
    if off_metadata["fixed_answer_quality"] != on_metadata["fixed_answer_quality"]:
        raise ValueError("Fixed answer or short positive control differs")

    off_order = sorted(off, key=lambda k: off[k][0])
    on_order = sorted(on, key=lambda k: on[k][0])
    off_origin, on_origin = off[off_order[0]][0], on[on_order[0]][0]
    first_wave = set(on_order[:16])
    requests = []
    for n, key in enumerate(off_order):
        a, b = off[key], on[key]
        requests.append({
            "input_sha256": key,
            "same_submission_wave": (n < 16) == (key in first_wave),
            "enabled_minus_disabled_ttft_seconds": (b[1] - b[0]) - (a[1] - a[0]),
            "enabled_minus_disabled_submit_seconds": (b[0] - on_origin) - (a[0] - off_origin),
            "enabled_minus_disabled_post_first_seconds": (b[-1] - b[1]) - (a[-1] - a[1]),
            "enabled_minus_disabled_end_seconds": (b[-1] - on_origin) - (a[-1] - off_origin),
        })
    off_score = off_metadata["formal"]["output_tokens_per_s"]
    on_score = on_metadata["formal"]["output_tokens_per_s"]
    return {
        "scope": (
            "Cold 32K C16 on the primary Ascend 910C host. Absolute scheduler log times use the host's "
            "UTC+08:00 clock, mapped to the independent client formal phase. Logged routing events "
            "are samples. A cold run may have a prior rejected compile-affected attempt."
        ),
        "disabled": off_metadata,
        "enabled": on_metadata,
        "enabled_throughput_increase_percent": (on_score / off_score - 1) * 100,
        "same_initial_wave_requests": len(set(off_order[:16]) & first_wave),
        "initial_wave_ttft_delta_median_seconds": median(x["enabled_minus_disabled_ttft_seconds"] for x in requests[:16]),
        "refill_submit_delta_median_seconds": median(x["enabled_minus_disabled_submit_seconds"] for x in requests[16:]),
        "requests": requests,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "stream_tools", "timing_tools"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
