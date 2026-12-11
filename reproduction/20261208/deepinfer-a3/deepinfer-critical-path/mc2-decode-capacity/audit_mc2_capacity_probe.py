"""Validate every EP16 MC2 graph record, including joined rank stdout lines."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def audit(path):
    raw = path.read_bytes()
    source = raw.decode()
    decoder = json.JSONDecoder()
    index = 0
    rows = {}
    done = set()
    while (start := source.find("{", index)) >= 0:
        try:
            row, index = decoder.raw_decode(source, start)
        except ValueError:
            index = start + 1
            continue
        if row.get("all_graphs_complete"):
            done.add(row["rank"])
        elif row.get("case"):
            key = row["case"], row["rank"]
            if key in rows:
                raise ValueError(f"Duplicate graph receipt {key}")
            rows[key] = row
    if done != set(range(16)) or len(rows) != 48:
        raise ValueError("Expected three graph scenarios and a completion receipt on all 16 ranks")
    summary = {}
    for case, target in (("uniform10", 10), ("mixed_max10", 10), ("uniform5", 5)):
        samples = [rows[case, rank] for rank in range(16)]
        expected = [[1920, 5120], [target * 96, 5120]]
        if any(row["capacity_per_rank"] != [20, target] or row["dispatch_tensor_shapes"] != expected or
               not row["bitwise_output_match"] or not row["counts_match"] for row in samples):
            raise ValueError(f"Unexpected MC2 replay or dispatch geometry in {case}")
        ms = []
        for mode in range(2):
            timing = [row["abba_stream_ms"][mode] for row in samples]
            if any(len(values) != 4 for values in timing):
                raise ValueError("Expected four timing windows for each arm")
            ms.append([max(values) for values in zip(*timing)])
        summary[case] = {"dp_rows": samples[0]["dp_rows"], "output_shape_by_arm": expected,
                         "slowest_rank_ms_by_arm": ms, "median_slowest_rank_ms_by_arm": [median(x) for x in ms],
                         "bitwise_and_expert_count_correct_ranks": 16}
    return {"scope": "Fixed production DeepInfer provider and EP16 MC2 group. Analytic synthetic activation and "
                     "routing fixtures. Group-wide capacity is fixed at graph capture; timing is per device graph replay.",
            "probe_stdout_sha256": sha256(raw).hexdigest(), "cases": summary, "completion_receipts": 16}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stdout", type=Path)
    print(json.dumps(audit(parser.parse_args().stdout), indent=2, allow_nan=False))
