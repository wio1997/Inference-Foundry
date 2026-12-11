"""Compare observed per-request Verify work and time under the same C16 inputs."""

import argparse
import json
from pathlib import Path
from statistics import median


def match(control, candidate):
    a, b = control["requests"], candidate["requests"]
    def by_input(rows):
        return {row["input_sha256"]: row for row in rows}

    assert len(a) == len(b) == len(by_input(a)) == len(by_input(b)) == 32
    for left, right in ((a[:16], b[:16]), (a[16:], b[16:])):
        assert by_input(left).keys() == by_input(right).keys()
    base = by_input(a)
    out = []
    for r in b:
        prev = base[r["input_sha256"]]
        x, y = prev["verify_rounds"], r["verify_rounds"]
        assert prev["proposed_drafts"] == 4 * x and r["proposed_drafts"] == 4 * y
        c, d = prev["post_first_s"] / x, r["post_first_s"] / y
        seconds = r["post_first_s"] - prev["post_first_s"]
        rounds_term = (y - x) * (c + d) / 2
        time_per_round_term = (d - c) * (x + y) / 2
        assert abs(rounds_term + time_per_round_term - seconds) < 1e-10
        out.append({
            "input_sha256": r["input_sha256"],
            "control": prev, "candidate": r,
            "verify_rounds_delta": y - x,
            "post_first_delta_s": seconds,
            "round_count_term_s": rounds_term,
            "time_per_round_term_s": time_per_round_term,
        })
    return out


def cohort(rows):
    metrics = ("verify_rounds_delta", "post_first_delta_s", "round_count_term_s", "time_per_round_term_s")
    def totals(label):
        proposed = sum(row[label]["proposed_drafts"] for row in rows)
        accepted = sum(row[label]["accepted_drafts"] for row in rows)
        return {
            "verify_rounds": sum(row[label]["verify_rounds"] for row in rows),
            "proposed_drafts": proposed, "accepted_drafts": accepted,
            "acceptance_fraction": accepted / proposed,
        }
    return {
        "count": len(rows),
        "medians": {name: median(r[name] for r in rows) for name in metrics},
        "totals": {label: totals(label) for label in ("control", "candidate")},
        "largest_post_first_regression": max(rows, key=lambda r: r["post_first_delta_s"]),
    }


def compare(control, candidate):
    pairs = match(control, candidate)
    return {
        "scope": "Same frozen cold C16 inputs with opt-in native counters, outside formal scoring",
        "decomposition": "Algebraic split of post-first wall time into Verify work and effective wall time per Verify. Includes waits and does not identify device cause.",
        "proposed_drafts_semantics": "Nominal proposal capacity reported by SGLang, four times Verify rounds",
        "source_acceptance_sha256": {label: data["accepted_phases_sha256"]
                                     for label,data in (("control", control), ("candidate", candidate))},
        "initial": cohort(pairs[:16]), "refill": cohort(pairs[16:]), "requests": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.control.read_bytes()), json.loads(args.candidate.read_bytes())),
                     indent=2, allow_nan=False))
