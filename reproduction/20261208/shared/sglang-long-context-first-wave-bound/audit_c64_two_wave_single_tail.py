"""Relate the cold 64K candidate's last client stream to native Decode reports."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
from statistics import median


ACCEPTED = "6d7eda0ee27cb78ac7546a0dd8a26c5871ebc074078ecf8676944d3c635549e5"
DECODE = re.compile(
    rb"^\[([\d :\-]+) DP(\d+) TP\d+ EP\d+ PID\d+\] Decode batch, #running-req: (\d+), "
    rb"[^\n]*?accept len: ([\d.]+), accept rate: ([\d.]+), npu graph: (True|False), "
    rb"gen throughput \(token/s\): ([\d.]+)", re.M,
)


def audit(stage, tools):
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    assert sha256(receipt.read_bytes()).hexdigest() == ACCEPTED
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    load = run_path(str(stage / "runtime/analyze_stream_timeline.py"))["load_times"]
    streams, _ = reader(receipt, load, 65536)
    assert len(streams) == 32
    key, runner_up = sorted(streams, key=lambda k: streams[k][-1], reverse=True)[:2]
    start, end = streams[runner_up][-1], streams[key][-1]
    assert end > start and streams[key][1] < start
    assert all(row[-1] <= start for k, row in streams.items() if k != key)
    anchor = json.loads((receipt.parent / "clock_anchor.json").read_bytes())
    offset = anchor["wall_epoch_seconds"] - anchor["monotonic_seconds"]
    phase, = (row for row in json.loads(receipt.read_bytes())["phase_checks"] if row["phase"] == "formal")
    clock = phase["SQLite_timestamp_contract"]
    assert abs(end + offset - clock["SQLite_last_request_wall"]) < .001
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    samples = []
    for stamp, dp, running, length, rate, graph, tps in DECODE.findall(log):
        second = datetime.fromisoformat(stamp.decode()).replace(tzinfo=timezone.utc).timestamp()
        if start + offset <= second and second + 1 <= end + offset:
            samples.append({"dp": int(dp), "running": int(running), "accept_length": float(length),
                            "accept_rate": float(rate), "graph": graph == b"True", "tps": float(tps)})
    assert samples and {sample["running"] for sample in samples} == {1}
    dps = {sample["dp"] for sample in samples}
    assert len(dps) == 1
    return {"scope": "One live client stream after the next-to-last finish. Decode report timestamp buckets wholly contained in that window. Native reports use rolling intervals.",
            "accepted_sha256": ACCEPTED, "server_log_sha256": sha256(log).hexdigest(),
            "last_input_sha256": key, "single_request_tail_s": end - start,
            "dp": dps.pop(), "samples": len(samples), "all_report_graph": all(s["graph"] for s in samples),
            "median_reported_accept_length": median(s["accept_length"] for s in samples),
            "median_reported_accept_rate": median(s["accept_rate"] for s in samples),
            "median_reported_output_tps": median(s["tps"] for s in samples)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("tools", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
