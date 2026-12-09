"""Count speculative rounds from request-completion logs in accepted cold 32K windows."""

from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys


STAMP = re.compile(r"^I(\d{8} \d\d:\d\d:\d\d\.\d+)")
NAMES = ("speculative_accepted_tokens", "speculative_proposed_tokens", "speculative_verified_rounds")


def inspect(run, offset):
    bench = run / "aisbench"
    receipt_path = bench / "formal_32768_validated.json"
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt["steady_activity_passed"] and receipt["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
    assert receipt["request"]["successful"] == 32
    bounds = [json.loads(line) for line in (bench / "phase_boundaries.jsonl").read_text().splitlines()]
    bounds = [event for event in bounds if event["phase"] == "formal" and event["input_tokens"] == 32768]
    start, end = (next(e["wall_epoch_seconds"] for e in reversed(bounds) if e["stage"] == label)
                  for label in ("before_CLI", "after_CLI"))
    log = run / "rank-0.log"
    completed = {}
    for line in log.read_text(errors="replace").splitlines():
        if 'request.cpp:' not in line or 'prompt_tokens: 32768,' not in line or 'generated_tokens: 1024,' not in line:
            continue
        stamp = STAMP.match(line)
        if stamp is None:
            continue
        t = datetime.strptime(stamp[1], "%Y%m%d %H:%M:%S.%f").replace(tzinfo=offset).timestamp()
        if not start <= t <= end:
            continue
        request = re.search(r"\brequest_id: ([^,]+),", line)[1]
        stats = tuple(int(re.search(rf"\b{name}: (\d+)", line)[1]) for name in NAMES)
        assert request not in completed or completed[request] == stats
        completed[request] = stats
    if len(completed) != 32:
        raise ValueError(f"Expected 32 observed request completions, got {len(completed)}")
    accepted, proposals, rounds = [sum(col) for col in zip(*completed.values())]
    return {
        "matched_completions": len(completed), "accepted_tokens": accepted, "proposed_tokens": proposals,
        "verified_rounds": rounds, "acceptance_fraction": accepted / proposals,
        "verified_rounds_per_request_median": median(r[2] for r in completed.values()),
        "formal_receipt_sha256": sha256(receipt_path.read_bytes()).hexdigest(),
        "log_sha256": sha256(log.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    a, b = map(Path, sys.argv[1:3])
    offset = timezone(timedelta(hours=float(sys.argv[3])))
    print(json.dumps({"scope": "32 条正式请求的服务端完成计数，按实际 AISBench 阶段边界过滤。",
                      "serial": inspect(a, offset), "reuse": inspect(b, offset)}, ensure_ascii=False, indent=2))
