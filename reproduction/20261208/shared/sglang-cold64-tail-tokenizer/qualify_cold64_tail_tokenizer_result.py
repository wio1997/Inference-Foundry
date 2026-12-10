"""Bind the measured tokenizer contrast to the selected cold-64K score."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


PROFILE = 65536
CONTROL_SHA = "1f375085a35bdd3b5020cf7c454f600d110ecbf2eab2d5d8d63a7fa6e4dffeb5"
CONTROL_SQLITE_SHA = "a8d80b0b20eb5e1702cef6ec4ee57713a255c18e38baff3b48cfd1732c7682e4"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"
KEYS = ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inspect(receipt):
    rows = {(row["input_tokens"], row["phase"]): row for row in receipt["phases"]}
    assert set(rows) == {(PROFILE, "warmup"), (PROFILE, "formal")}
    assert all(not row["steady_activity"]["observed_activity"] for row in rows.values())
    formal = rows[PROFILE, "formal"]
    assert (formal["valid_requests"], formal["output_tokens_per_request"],
            formal["peak_client_concurrency"]) == (32, 1024, 16)
    metrics, = receipt["formal_metrics"]
    assert metrics["input_tokens"] == PROFILE
    times = [(row["start"], row["first_token"], row["end"]) for row in formal["timestamps_s"]]
    assert len(times) == 32
    return formal["output_tokens_per_s"], metrics, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "targets", "phase_tool", "results"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    assert digest(args.control) == CONTROL_SQLITE_SHA
    control = read(args.control)
    result = args.results
    source = result / "qualified-sqlite.json"
    activation_path = result / "formal-tail-tokenizer-hits.json"
    paired_path = result / "paired-tokenizer.json"
    candidate, activation, paired = map(read, (source, activation_path, paired_path))
    assert paired["input_tokens"] == PROFILE
    before = paired["baseline"]
    after = paired["dynamic_batch_tokenizer"]
    assert before["accepted_phases_sha256"] == CONTROL_SHA
    assert after["accepted_phases_sha256"] == activation["accepted_phases_sha256"]
    assert activation["fixed_answer_sha256"] == QUALITY
    assert set(map(int, activation["formal_marker_counts_by_rank"])) == set(range(16))
    assert all(count > 0 for count in activation["formal_marker_counts_by_rank"].values())
    assert set(activation["observed_local_rows"]) <= {0, 32}
    assert activation["observed_common_dispatch_rows"] == [32]
    metrics_by_arm, phase_by_arm = {}, {}
    phases = run_path(str(args.phase_tool))["phases"]
    for arm, receipt, route in (("control", control, before), ("candidate", candidate, after)):
        tps, metrics, times = inspect(receipt)
        assert metrics == route["formal_metrics"]
        metrics_by_arm[arm] = {"output_tps": tps, **{key: metrics[key] for key in KEYS}}
        phase_by_arm[arm] = phases(dict(enumerate(times)))
    references, = (row["metrics"] for row in read(args.targets)["profiles"]
                   if row["input_tokens"] == PROFILE)
    old, new = metrics_by_arm["control"], metrics_by_arm["candidate"]
    targets = {key: row["fusion_target"] for key, row in references.items()}
    for key, row in references.items():
        assert abs(old[key] - row["fusion_measured"]) < 1e-6
    passed = {key: (value >= targets[key] if key == "output_tps" else value <= targets[key])
              for key, value in new.items()}
    candidate["fixed_answer_quality"] = [{
        "input_tokens": PROFILE, "fixed_answer_exact": 16,
        "short_positive_controls_exact": 2, "receipt_sha256": QUALITY,
    }]
    candidate["tokenizer_tail_proof"] = {
        "formal_activation_sha256": digest(activation_path),
        "paired_tokenizer_sha256": digest(paired_path),
        "sqlite_export_sha256": digest(source),
    }
    def save(name, data):
        (result / name).write_text(json.dumps(data, indent=2) + "\n")

    save("cold64-tail-tokenizer-qualified-sqlite.json", candidate)
    save("cold64-tail-tokenizer-disposition.json", {
        "scope": "Same-host cold 64K control and one dynamic-batch-tokenizer candidate.",
        "metrics": metrics_by_arm, "candidate_pass": passed, "targets": targets,
        "client_phases_s": phase_by_arm,
        "output_tps_change_pct": 100 * (new["output_tps"] / old["output_tps"] - 1),
        "higher_qualified_throughput": new["output_tps"] > old["output_tps"],
        "qualified_candidate_sha256": digest(result / "cold64-tail-tokenizer-qualified-sqlite.json"),
    })


if __name__ == "__main__":
    main()
