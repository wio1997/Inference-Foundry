"""Compare retained scheduler observations within cold 256K request windows."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

LEADERS = (0, 4, 8, 12)
STAT = re.compile(
    r"\[INFO (\d\d-\d\d \d\d:\d\d:\d\d).*?RANK (\d+), GPU \d+, step (\d+), \[stats\] \("
    r".*?running (\d+) \| pending (\d+) \| chunked (\d+) .*?"
    r"KV_cache_usage ([\d.]+)%.*?prefill/decode ([\d.]+)%/([\d.]+)%"
)
TIMER = re.compile(r"RANK (\d+), GPU \d+, step (\d+), \[(cpu|cuda)\] \((.*)")
FIELD = re.compile(r"([\w:.-]+) cur[\d.]+ms/mean([\d.]+)ms/max[\d.]+ms/(\d+)calls")


def audit(run):
    p = run / "aisbench"
    validated = p / "formal_262144_validated.json"
    if validated.exists():
        t = json.loads(validated.read_bytes())["timing"]
        begin, end = t["SQLite_first_request_wall"], t["SQLite_last_request_wall"]
        scope = "complete formal client interval"
    else:
        records = [json.loads(line) for line in (p / "phase_boundaries.jsonl").read_text().splitlines()]
        phase = next(r for r in records if r["phase"] == "formal" and r["stage"] == "before_CLI")
        begin, end = phase["wall_epoch_seconds"], float("inf")
        scope = "open formal CLI interval as observed"
    year = datetime.fromtimestamp(begin, timezone.utc).year
    raw = (run / "engine.log").read_bytes()
    samples, timing = {}, {}
    for line in raw.decode(errors="replace").splitlines():
        stat = STAT.search(line)
        if stat:
            stamp, rank, step, active, pending, chunked, usage, prefill, decode = stat.groups()
            rank, step = int(rank), int(step)
            timestamp = datetime.strptime(f"{year}-{stamp}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            if rank in LEADERS and begin + 1 < timestamp < end - 1:
                samples[rank, step] = {
                    "offset_seconds": timestamp - begin, "running": int(active),
                    "pending": int(pending), "chunked": int(chunked),
                    "kv_percent": float(usage), "prefill_percent": float(prefill),
                    "decode_percent": float(decode),
                }
        timer = TIMER.search(line)
        if timer:
            rank, step, kind, payload = timer.groups()
            pair = int(rank), int(step)
            if pair[0] in LEADERS:
                timing.setdefault(pair, {})[kind] = {
                    k: (float(mean), int(count)) for k, mean, count in FIELD.findall(payload)
                }

    windows = []
    for step in sorted({step for _, step in samples}):
        if not all((rank, step) in samples for rank in LEADERS):
            continue
        data = {rank: samples[rank, step] for rank in LEADERS}
        row = {"step": step, "leaders": data}
        whole = all((rank, step - 100) in samples for rank in LEADERS)
        cpu = [timing.get((rank, step), {}).get("cpu", {}) for rank in LEADERS]
        if whole and all(x.get("engine_step:prefill", (0, 0))[1] == 100 and "engine_step:decode" not in x for x in cpu):
            row["pure_prefill_steps"] = 100
            row["device_timers"] = {
                rank: {k: v for k, v in timing.get((rank, step), {}).get("cuda", {}).items()
                       if k in ("device_forward", "mlp")} for rank in LEADERS
            }
        windows.append(row)

    return {"scope":scope,"interval_start_epoch":begin,
            "engine_log_prefix_sha256":sha256(raw).hexdigest(),"engine_log_prefix_bytes":len(raw),
            "input_tokens":262144,"observed_joint_snapshots":len(windows),
            "joint_windows_with_two_running_and_pending_in_each_dp":
                [x["step"] for x in windows if all(r["running"] == 2 and r["pending"] > 0 for r in x["leaders"].values())],
            "observations":windows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path, nargs="+")
    a = cli.parse_args()
    print(json.dumps([audit(r) for r in a.runs], indent=2))
