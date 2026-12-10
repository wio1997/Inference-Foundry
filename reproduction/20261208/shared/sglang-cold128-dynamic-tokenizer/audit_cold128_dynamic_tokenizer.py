"""Check cold-128K TTFT and the first-wave dispatch span for both arms."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


def examine(stage, expect_flag, input_tokens):
    assert (stage / "formal.exit").read_text().strip() == "0"
    report, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    accepted = report.read_bytes()
    doc = json.loads(accepted)
    phase, = (row for row in doc["phase_checks"]
              if row["input_tokens"] == input_tokens and row["phase"] == "formal")
    metrics, = (row for row in doc["formal_metrics"] if row["input_tokens"] == input_tokens)
    assert (phase["successful"], phase["output_tokens"], phase["max_concurrency"]) == (32, 1024, 16)
    assert phase["exact_actual_inputs_match_shared_dataset"] and not phase["steady_activity"]["observed_activity"]
    log = stage / "runtime/baseline/sglang/server.log"
    expected = rf"['\"]enable_dynamic_batch_tokenizer['\"]:\s*{expect_flag}"
    with log.open(errors="replace") as stream:
        assert any(re.search(expected, line) for line in stream if "server_args=" in line)

    window = phase["SQLite_timestamp_contract"]
    assert window["SQLite_contained_by_CLI_wall"]
    first, last = window["SQLite_first_request_wall"], window["SQLite_last_request_wall"]
    route_log = (stage / "runtime/refill_route_audit.jsonl").read_bytes()
    routes = sorted((r for r in map(json.loads, route_log.splitlines()) if first <= r["wall"] <= last),
                    key=lambda r: r["wall"])
    assert len(routes) == len({r["rid"] for r in routes}) == 32
    assert routes[15]["wall"] < routes[16]["wall"]
    initial = routes[:16]
    return {
        "formal_metrics": metrics,
        "accepted_phases_sha256": sha256(accepted).hexdigest(),
        "route_log_sha256": sha256(route_log).hexdigest(),
        "first_16_backend_routes_elapsed_s": [initial[0]["wall"] - first, initial[-1]["wall"] - first],
        "first_16_backend_route_span_s": initial[-1]["wall"] - initial[0]["wall"],
        "first_16_dp_counts": dict(Counter(r["selected"] for r in initial)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--input-tokens", type=int, choices=(131072, 262144), default=131072)
    args = parser.parse_args()
    print(json.dumps({
        "scope": "同主机同档，两批相同计分输入。路由窗口按已验收 SQLite 墙时取样，未连接逐条客户端与服务 RID。",
        "input_tokens": args.input_tokens,
        "baseline": examine(args.control, False, args.input_tokens),
        "dynamic_batch_tokenizer": examine(args.candidate, True, args.input_tokens),
    }, ensure_ascii=False, indent=2))
