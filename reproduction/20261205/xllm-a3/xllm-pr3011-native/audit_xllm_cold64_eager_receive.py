"""Bind eager receive-limit coverage to a completed cold-64K attempt."""

import argparse
from ast import literal_eval
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re


CHOICE = re.compile(r"^[IWEF](\d{8} \d\d:\d\d:\d\d\.\d+) .*TASK18_A3_EAGER_RECEIVE "
                    r"limits=(\([\d, ]+\)) raw_rows=(\([\d, ]+\))")
WORKSPACE = re.compile(r"TASK18_CANN_MEGAMOE_WORKSPACE event=(watermark|allocation_error) "
                       r"bytes=(\d+) rows=(\d+) hidden=(\d+) topk=(\d+) ep=(\d+) "
                       r"experts=(\d+) cap=(\d+) max_recv=(\d+) ccl_bytes=(\d+) quant=(\d+)")
NATIVE_FIELDS = ("bytes", "rows", "hidden", "topk", "ep", "experts", "cap", "max_recv", "ccl_bytes", "quant")
OOM = re.compile(r"^E(\d{4} \d\d:\d\d:\d\d\.\d+) .*NPU out of memory\. Tried to allocate "
                 r"(\d+\.\d+ (?:GiB|MiB)).*? (\d+\.\d+ (?:GiB|MiB)) free;")
STACK_CALL = re.compile(r"deepseek_v41\.py\(\d+\): ([A-Za-z_]+)")
TILES = re.compile(r"TASK18_(REPLAY_HC_TILING|FFN_HC_REUSE) rows=(\d+) tile_rows=(\d+)")


def read_phase(root, stage):
    path = root / "aisbench" / f"{stage}_65536_validated.json"
    if not path.is_file():
        return None
    data = path.read_bytes()
    doc = json.loads(data)
    expected = 16 if stage == "warmup" else 32
    request = doc["request"]
    assert request["successful"] == expected and request["max_concurrency"] == 16
    assert request["input_tokens"] == 65536 and request["output_tokens"] == 1024
    assert request["exact_actual_inputs_match_shared_dataset"]
    interval = [doc["timing"][key] for key in ("SQLite_first_request_wall", "SQLite_last_request_wall")]
    metrics = {name: doc["aisbench"][name] for name in (
        "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms",
    ) if "aisbench" in doc and name in doc["aisbench"]}
    return {"tps": request["output_tokens_per_s"], "requests": expected,
            "sqlite_wall_interval": interval, "sha256": sha256(data).hexdigest(),
            "steady_activity_passed": doc["steady_activity_passed"],
            "compile_markers": doc["compile_markers"], "changed_compile_artifacts": doc["changed_compile_artifacts"],
            "latencies_ms": metrics}


def parse_rank(path, tz, phases):
    data = path.read_bytes()
    counts = Counter()
    errors = []
    watermarks = []
    allocator_errors = []
    tiling_markers = Counter()
    latest = None
    lines = data.decode(errors="replace").splitlines()
    for index, line in enumerate(lines):
        if tile := TILES.search(line):
            kind, rows, width = tile.groups()
            tiling_markers[(kind, int(rows), int(width))] += 1
        if choice := CHOICE.match(line):
            stamp, limits, rows = choice.groups()
            when = datetime.strptime(stamp, "%Y%m%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
            limits, rows = literal_eval(limits), literal_eval(rows)
            assert len(rows) == 4 and limits and all(value in (0, 24576, 49152, 73728) for value in limits)
            phase = next((name for name, interval in phases.items() if interval[0] <= when <= interval[1]),
                         "outside_validated_windows")
            latest = {"limits": limits, "raw_dp_rows": rows, "phase": phase, "observed_epoch": when}
            counts[(phase, sum(value > 0 for value in rows), limits)] += 1
        if witness := WORKSPACE.search(line):
            event, *values = witness.groups()
            record = dict(zip(NATIVE_FIELDS, map(int, values)))
            if event == "allocation_error":
                errors.append({"native": record, "preceding_logged_choice_on_rank": latest})
            else:
                watermarks.append(record)
        if memory := OOM.match(line):
            stamp, requested, free = memory.groups()
            stack = [match[1] for next_line in lines[index + 1:index + 20]
                     if (match := STACK_CALL.search(next_line))]
            allocator_errors.append({"clock": stamp, "requested": requested, "free": free,
                                     "model_calls": stack, "preceding_logged_choice_on_rank": latest})
    return {"log_sha256": sha256(data).hexdigest(), "allocation_errors": errors,
            "allocator_errors": allocator_errors,
            "tiling_marker_counts": [{"kind": key[0], "rows": key[1], "tile_rows": key[2], "hits": value}
                                     for key, value in sorted(tiling_markers.items())],
            "workspace_watermarks": watermarks,
            "counts": [{"phase": key[0], "nonempty_dp_groups": key[1], "limits": key[2], "forwards": value}
                       for key, value in sorted(counts.items())]}


def audit(root, status, utc_offset):
    phases = {name: read_phase(root, name) for name in ("warmup", "formal")}
    intervals = {(name if receipt["steady_activity_passed"] else f"{name}_compile_affected"): receipt["sqlite_wall_interval"]
                 for name, receipt in phases.items() if receipt}
    tz = timezone(timedelta(hours=utc_offset))
    quality = root / "fixed-answer-65536.json"
    quality_receipt = None
    if quality.is_file():
        data = quality.read_bytes()
        q = json.loads(data)
        expected = {"cases": 16, "short_controls": 2}
        passed = {key: sum(item["exact_rendered_answer"] for item in q[key]) for key in expected}
        quality_receipt = {"all_match": passed == expected, "match_counts": passed, "sha256": sha256(data).hexdigest()}
    if status == 0:
        assert phases["formal"] and phases["formal"]["steady_activity_passed"]
        assert quality_receipt and quality_receipt["all_match"]
    ownership = root / "aisbench" / "ownership.jsonl"
    samples = [json.loads(line) for line in ownership.read_text().splitlines()] if ownership.is_file() else []
    return {"controller_exit": status, "phases": phases, "fixed_answer": quality_receipt,
            "ownership_counts": [{key: row[key] for key in ("phase", "task_pids", "foreign_processes")}
                                 for row in samples],
            "rank_evidence": {rank: parse_rank(root / f"rank-{rank}.log", tz, intervals) for rank in range(16)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("status", type=int)
    parser.add_argument("utc_offset", type=int)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2, allow_nan=False))
