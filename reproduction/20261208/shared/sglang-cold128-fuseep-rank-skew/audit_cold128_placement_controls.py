"""Account for request and scheduler changes across both cold-128K controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

from qualify_fuseep_placement_pair import split_client_phases


def audit(job, reference, history_export, formal_reader, cohort_reader):
    pair = json.loads((job / "paired-placements.json").read_bytes())
    roots = {"history": reference}
    roots.update({k: Path((job / f"{k}.path").read_text().strip()).resolve(strict=True) for k in ("control", "candidate")})
    exports = {"history": history_export}
    exports.update({k: job / f"{k}-qualified-sqlite.json" for k in ("control", "candidate")})
    formal = run_path(str(formal_reader))["formal"]
    tools = run_path(str(cohort_reader))
    stream_times = run_path(str(reference / "runtime/analyze_stream_timeline.py"))["load_times"]
    observed = {}
    intervals = {}
    texts = {}
    for name, root in roots.items():
        accepted, = (root / "runtime/results/sglang").glob("*/accepted_phases.json")
        texts[name] = {}
        intervals[name], source = formal(accepted, stream_times, 131072, predictions=texts[name])
        if name != "history":
            assert source == pair["results"][name]["accepted_sha256"]
        raw = exports[name].read_bytes()
        exported = json.loads(raw)
        record, = exported["formal_metrics"]
        observed[name] = {"accepted_sha256": source, "sqlite_sha256": sha256(raw).hexdigest(),
                          "output_tps": record["aggregate_output_tokens_per_s"],
                          "client_seconds": split_client_phases(exported, record["duration_s"]),
                          "scheduler": tools["scheduler"](root, accepted, 131072)}
    keys = set(intervals["control"])
    assert len(keys) == 32 and all(set(rows) == keys for rows in intervals.values())
    comparisons = {}
    for left, right in (("history", "control"), ("control", "candidate")):
        a, b = intervals[left], intervals[right]
        first = set(sorted(a, key=lambda k: a[k][0])[:16])
        second = set(sorted(b, key=lambda k: b[k][0])[:16])
        result = {"matched_initial_wave": len(first & second),
                  "all_matched_requests": tools["request_stats"](sorted(keys), a, b, texts[left], texts[right])}
        if first & second:
            result["matched_initial_requests"] = tools["request_stats"](
                sorted(first & second), a, b, texts[left], texts[right])
        comparisons[f"{right}_versus_{left}"] = result
    return {"scope": "Matched frozen requests. Scheduler acceptance counts are periodic samples. The historical control is a separate execution.",
            "arms": observed, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "reference", "history_export", "formal_reader", "cohort_reader"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(*(path.resolve(strict=True) for path in vars(args).values())), indent=2))
