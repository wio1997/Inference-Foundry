"""Bind formal cold-32K request identity and examine the slowest shared stream."""

import ast
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import statistics
import sys


def formal(accepted, load_times, input_tokens=32768, predictions=None):
    raw = accepted.read_bytes()
    bundle = json.loads(raw)
    phase, = (v for v in bundle["phase_checks"] if v["phase"] == "formal" and v["input_tokens"] == input_tokens)
    assert (phase["successful"], phase["output_tokens"], phase["max_concurrency"]) == (32, 1024, 16)
    assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
    return read_streams(accepted.parent, phase, load_times, predictions), sha256(raw).hexdigest()


def read_streams(run, phase, load_times, predictions=None, *, expected_count=32):
    run = run.resolve(strict=True)
    details = (run / phase["details"]).resolve(strict=True)
    details.relative_to(run)
    source = details.read_bytes()
    assert sha256(source).hexdigest() == phase["details_sha256"]
    streams = {}
    with ExitStack() as stack:
        databases = {}
        for line in source.split(b"\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            assert (row["success"], row["input_tokens"], row["output_tokens"]) == (True, phase["input_tokens"], 1024)
            dbpath = (details.parent / "db_data" / row["db_name"]).resolve(strict=True)
            dbpath.relative_to(details.parent)
            if dbpath not in databases:
                databases[dbpath] = stack.enter_context(closing(sqlite3.connect(dbpath.as_uri() + "?mode=ro", uri=True)))
            ref = row["time_points"]
            if isinstance(ref, str):
                ref = ast.literal_eval(ref)
            data = load_times(databases[dbpath], ref["__db_ref__"])
            key = sha256(json.dumps(row["input"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            assert key not in streams
            streams[key] = data
            if predictions is not None:
                predictions[key] = row["prediction"]
    assert len(streams) == expected_count
    return streams


def stream_stats(times, origin):
    gaps = [b - a for a, b in zip(times[1:], times[2:])]
    return {"start_s": times[0] - origin, "first_token_s": times[1] - origin, "end_s": times[-1] - origin,
            "post_first_s": times[-1] - times[1], "stream_gaps_count": len(gaps),
            "max_stream_gap_s": max(gaps, default=0.0), "last_gap_s": gaps[-1] if gaps else None,
            "sum_gaps_gt250ms_s": sum(gap for gap in gaps if gap > .25),
            "gap_median_s": statistics.median(gaps) if gaps else None}


def main():
    control, candidate, reference = [Path(p).resolve(strict=True) for p in sys.argv[1:]]
    sys.path.insert(0, str(reference))
    from analyze_stream_timeline import load_times

    a, ah = formal(control, load_times)
    b, bh = formal(candidate, load_times)
    assert a.keys() == b.keys()
    match = max(b, key=lambda request: b[request][-1])
    a0, b0 = (min(t[0] for t in rows.values()) for rows in (a, b))
    print(json.dumps({"scope":"同一冻结输入匹配客户端时间点。输出帧间隔不等同单轮设备耗时。",
                      "source_sha256": {"routed": ah, "shared": bh}, "matched_inputs": len(a),
                      "last_shared_request_sha256": match,
                      "same_request": {"routed": stream_stats(a[match], a0),
                                       "shared": stream_stats(b[match], b0)}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
