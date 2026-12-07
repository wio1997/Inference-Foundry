"""Read target route witnesses inside the recorded profiler interval."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


LOG_TIME = r"[IWEF](\d{8} \d{2}:\d{2}:\d{2}\.\d+)"
STEP = re.compile(LOG_TIME + r"[^\n]*?TASK18 ACL target step=(\d+) phase=(\S+) route=(\S+) rows=(\d+) padded_rows=(\S+)")


def check(run):
    raw = (run / "decode-profile-capture.json").read_bytes()
    capture = json.loads(raw)
    assert capture["capture_succeeded"] and len(capture["streams"]) == 16
    ranks = []
    for rank in range(16):
        body = (run / f"rank-{rank}.log").read_bytes()
        log = body.decode(errors="replace")
        start, = re.findall(LOG_TIME + r"[^\n]*?NPU profiler started on device ", log)
        end, = re.findall(LOG_TIME + r"[^\n]*?NPU profiler stopped on device ", log)
        assert start < end
        events = [(int(step), phase, route, int(rows), padded) for ts, step, phase, route, rows, padded in
                  STEP.findall(log) if start <= ts <= end]
        if not events or not any(phase == "decode" for _, phase, _, _, _ in events):
            raise ValueError(f"No target Decode route in the captured window on rank {rank}")
        hist = Counter((phase, route, rows, padded) for _, phase, route, rows, padded in events)
        ranks.append({"rank": rank, "begin": start, "end": end, "log_sha256": sha256(body).hexdigest(),
                      "routes": [(*key, count) for key, count in sorted(hist.items())]})
    return {"capture_sha256": sha256(raw).hexdigest(),
            "rows": ["local_batch_phase", "route", "input_rows", "bucket_rows", "events"], "ranks": ranks}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    print(json.dumps(check(args.run), indent=2))
