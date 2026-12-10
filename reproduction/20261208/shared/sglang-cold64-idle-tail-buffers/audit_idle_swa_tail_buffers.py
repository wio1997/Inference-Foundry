"""Check the selected 64K control, score, and zero-sender activation."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


CONTROL = "1f375085a35bdd3b5020cf7c454f600d110ecbf2eab2d5d8d63a7fa6e4dffeb5"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
METRICS = ("aggregate_output_tokens_per_s", "ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
MARKER = re.compile(
    rb"TASK18_SWATAIL_NATIVE_MOE rank=(\d+) layer=(\d+) local_rows=(\d+) "
    rb"dispatch_rows=(\d+) step=(\d+) wall_ns=(\d+) idle_constant=(\d+)"
)


def read(stage):
    accepted, = stage.glob("runtime/results/sglang/*/accepted_phases.json")
    source = accepted.read_bytes()
    data = json.loads(source)
    assert (stage / "formal.exit").read_text().strip() == "0"
    assert sha256((stage / "fixed-answer-65536.json").read_bytes()).hexdigest() == QUALITY
    by_phase = {row["phase"]: row for row in data["phase_checks"]}
    assert set(by_phase) == {"warmup", "formal"} and len(data["phase_checks"]) == 2
    for name, count in {"warmup": 16, "formal": 32}.items():
        phase = by_phase[name]
        assert (phase["input_tokens"], phase["output_tokens"],
                phase["max_concurrency"], phase["successful"]) == (65536, 1024, 16, count)
        assert phase["exact_actual_inputs_match_shared_dataset"]
        assert not phase["steady_activity"]["observed_activity"]
    formal = by_phase["formal"]
    detail = (accepted.parent / formal["details"]).read_bytes()
    assert sha256(detail).hexdigest() == formal["details_sha256"]
    prompts = {sha256(json.loads(row)["input"].encode()).hexdigest() for row in detail.splitlines()}
    assert len(prompts) == 32
    score, = data["formal_metrics"]
    return sha256(source).hexdigest(), prompts, formal["SQLite_timestamp_contract"], score


def compare(control, candidate, receipt):
    before, old, _, control_metrics = read(control)
    after, new, window, candidate_metrics = read(candidate)
    assert before == CONTROL and old == new
    sourced = receipt.read_bytes()
    assert json.loads(sourced)["formal_metrics"] == [candidate_metrics]
    first, last = window["SQLite_first_request_wall"], window["SQLite_last_request_wall"]
    assert window["SQLite_contained_by_CLI_wall"]
    log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()
    rows = [tuple(map(int, row)) for row in MARKER.findall(log)]
    formal = [row for row in rows if first <= row[5] / 1e9 <= last]
    assert set(row[0] for row in formal) == set(range(16))
    assert all(layer == 20 and 0 <= local <= common <= 32
               and flag == int(common == 32 and local == 0)
               for _, layer, local, common, _, _, flag in formal)
    idle = Counter(row[0] for row in formal if row[-1])
    assert idle
    return {
        "scope": "Same-host cold 64K using only reusable eager SWA tail zero-sender inputs.",
        "control_accepted_sha256": before, "candidate_accepted_sha256": after,
        "candidate_sqlite_sha256": sha256(sourced).hexdigest(), "fixed_answer_sha256": QUALITY,
        "control": {key: control_metrics[key] for key in METRICS},
        "candidate": {key: candidate_metrics[key] for key in METRICS},
        "all_tail_samples": dict(sorted(Counter(row[0] for row in formal).items())),
        "idle_constant_samples": dict(sorted(idle.items())), "log_sha256": sha256(log).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "receipt"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
