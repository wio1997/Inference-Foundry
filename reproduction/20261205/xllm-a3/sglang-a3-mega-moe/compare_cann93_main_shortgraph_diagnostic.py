"""Compare a rejected short-graph window to the selected main-host cold 32K arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median

from audit_cann93_cold32_stream_tail import formal, read_streams, stream_stats


def compare(control, diagnostic, audit_path, timeline):
    load_times = run_path(str(timeline))["load_times"]
    selected_output, diagnostic_output = {}, {}
    selected_rows, selected_sha = formal(control, load_times, predictions=selected_output)
    raw = audit_path.read_bytes()
    audit = json.loads(raw)
    if (audit["formal_qualification"] != "rejected"
            or not audit["requests"]["exact_actual_inputs_match_shared_dataset"]
            or not audit["sqlite_timing"]["SQLite_contained_by_CLI_wall"]):
        raise ValueError("Expected a recognized diagnostic with preserved client timing and input identity")
    diagnostic_rows = read_streams(diagnostic, audit["requests"], load_times, diagnostic_output)
    if selected_rows.keys() != diagnostic_rows.keys():
        raise ValueError("Selected and diagnostic request inputs do not match")
    arms = {"selected": selected_rows, "short_graph_diagnostic": diagnostic_rows}
    origins = {name: min(row[0] for row in clocks.values()) for name, clocks in arms.items()}

    def describe(key):
        return {
            "input_sha256": key,
            "output_text_exact": selected_output[key] == diagnostic_output[key],
            "both_arms": {name: stream_stats(clocks[key], origins[name]) for name, clocks in arms.items()},
        }

    elapsed_delta = []
    for key in selected_rows:
        a, b = selected_rows[key], diagnostic_rows[key]
        elapsed_delta.append((b[-1] - b[1]) - (a[-1] - a[1]))
    preceding_completions = {}
    for name, rows in arms.items():
        last = max(rows, key=lambda key: rows[key][-1])
        submitted = rows[last][0]
        completed = [key for key, row in rows.items() if row[-1] <= submitted]
        if completed:
            nearest = max(completed, key=lambda key: rows[key][-1])
            preceding_completions[name] = {
                "other_requests_in_flight_at_submission": sum(
                    row[0] < submitted < row[-1] for row in rows.values()
                ),
                "latest_prior_client_completion_to_submission_s": submitted - rows[nearest][-1],
                "latest_prior_client_completion": describe(nearest),
            }
    return {
        "scope": "Paired retained client events on the main acceptance host. The short-graph result is a rejected diagnostic.",
        "matched_inputs": len(selected_rows),
        "exact_generated_text_matches": sum(selected_output[key] == diagnostic_output[key] for key in selected_rows),
        "post_first_delta_s": {
            "min": min(elapsed_delta), "median": median(elapsed_delta), "max": max(elapsed_delta),
            "requests_faster": sum(delta < 0 for delta in elapsed_delta),
        },
        "last_completion": {name: describe(max(rows, key=lambda key: rows[key][-1])) for name, rows in arms.items()},
        "preceding_completions": preceding_completions,
        "last_first_token": {name: describe(max(rows, key=lambda key: rows[key][1])) for name, rows in arms.items()},
        "continuous_tail_after_last_first_token_s": {
            name: max(row[-1] for row in rows.values()) - max(row[1] for row in rows.values())
            for name, rows in arms.items()
        },
        "longest_stream": {name: describe(max(rows, key=lambda key: rows[key][-1] - rows[key][1])) for name, rows in arms.items()},
        "source_sha256": {"selected_accepted_phases": selected_sha, "diagnostic_audit": sha256(raw).hexdigest()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "diagnostic", "audit_path", "timeline"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.control, args.diagnostic, args.audit_path, args.timeline), indent=2))
