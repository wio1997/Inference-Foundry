"""Audit qualified cold-32K data and real coverage of both ordered Engram lookups."""

import argparse
import json
from pathlib import Path
import re
from runpy import run_path


def audit(control, job):
    treatment = Path((job / "candidate.path").read_text().strip()).resolve(strict=True)
    treatment.relative_to(job.resolve(strict=True))
    launch = json.loads((job / "ordered-launch-review.json").read_bytes())
    assert launch["same_serving_args"]
    logs = treatment / "runtime/baseline/sglang/server.log"
    marks = re.compile(r"TASK18 ordered Engram lookahead rank=(\d+) layer=(\d+) rows=(\d+)")
    covered = {1: {}, 14: {}}
    with logs.open() as stream:
        for line in stream:
            match = marks.search(line)
            if match:
                rank, layer, rows = map(int, match.groups())
                assert rows > 0 and rank not in covered[layer]
                covered[layer][rank] = rows
    assert all(set(group) == set(range(16)) for group in covered.values())

    reference = run_path(str(job / "audit_cold32_split_pair.py"))["compare"]
    result = reference(
        control, treatment,
        run_path(str(job / "audit_cann93_cold32_stream_tail.py"))["formal"],
        run_path(str(treatment / "runtime/analyze_stream_timeline.py"))["load_times"],
        run_path(str(job / "audit_common_stream_gaps.py"))["measure"],
    )
    result["scope"] = "Same-host cold 32K, fixed C16, 1024 output, four proposals. Ordered Prefill Engram lookahead."
    result["actual_trigger_by_layer_and_rank"] = covered
    result["launch"] = launch
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("job", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
