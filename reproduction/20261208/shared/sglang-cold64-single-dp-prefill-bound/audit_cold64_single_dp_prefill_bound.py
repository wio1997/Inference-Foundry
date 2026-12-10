"""Check score validity and actual one-DP receive-bound activation."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from audit_idle_swa_tail_buffers import CONTROL, QUALITY, METRICS, read


BOUND = re.compile(rb"TASK18_ONE_DP_PREFILL_BOUND rank=(\d+) layer=(\d+) rows=(\d+) "
                   rb"capacity=(\d+) step=(\d+) wall_ns=(\d+)")
TAIL = re.compile(rb"TASK18_SWATAIL_NATIVE_MOE rank=(\d+) layer=(\d+) local_rows=(\d+) "
                  rb"dispatch_rows=(\d+) step=(\d+) wall_ns=(\d+)")


def audit(control, candidate, export):
    before, old, _, old_metrics = read(control)
    after, new, window, new_metrics = read(candidate)
    assert before == CONTROL and old == new and window["SQLite_contained_by_CLI_wall"]
    raw = export.read_bytes()
    assert json.loads(raw)["formal_metrics"] == [new_metrics]
    first, last = window["SQLite_first_request_wall"], window["SQLite_last_request_wall"]
    log = (candidate / "runtime/baseline/sglang/server.log").read_bytes()

    def formal(marker):
        rows = [tuple(map(int, match)) for match in marker.findall(log)]
        return [row for row in rows if first <= row[-1] / 1e9 <= last]

    tail = formal(TAIL)
    assert {row[0] for row in tail} == set(range(16))
    assert all(l == 20 and 0 <= local <= common <= 32 for _, l, local, common, _, _ in tail)
    bound = formal(BOUND)
    assert all(layer == 0 and rows in (0, 2048) and limit == 49152
               for _, layer, rows, limit, _, _ in bound)
    per_step = defaultdict(dict)
    for rank, _, rows, _, step, _ in bound:
        assert rank not in per_step[step]
        per_step[step][rank] = rows
    complete = [shape for shape in per_step.values() if set(shape) == set(range(16))]
    for shape in complete:
        assert Counter(shape.values()) == {0: 12, 2048: 4}
        groups = {rank // 4 for rank, rows in shape.items() if rows}
        assert len(groups) == 1

    return {
        "scope": "Same-node frozen cold-64K pair. Only early HC row-sharded one-DP Prefill can use the bound.",
        "control_accepted_sha256": before, "candidate_accepted_sha256": after,
        "fixed_answer_sha256": QUALITY, "sqlite_sha256": sha256(raw).hexdigest(),
        "control": {name: old_metrics[name] for name in METRICS},
        "candidate": {name: new_metrics[name] for name in METRICS},
        "tail_samples": dict(sorted(Counter(row[0] for row in tail).items())),
        "bound_samples": dict(sorted(Counter(row[0] for row in bound).items())),
        "complete_bound_sample_steps": len(complete),
        "log_sha256": sha256(log).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "export"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
