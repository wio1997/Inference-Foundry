"""Compare CANN collective activity across independent decode captures."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import json
from pathlib import Path

from summarize_sglang_prefill_device_coverage import interval_union


COLLECTIVES = ("allgather", "allreduce", "alltoall", "reducescatter", "broadcast", "send", "recv")
MASK_EXPANSION = "aclnnRepeatInterleaveIntWithDim_RepeatInterleave_RepeatInterleave"


def group_collectives(source):
    records = defaultdict(list)
    mask_count = 0
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Op Name"] == MASK_EXPANSION:
                mask_count += 1
            if row["Task Type"] != "COMMUNICATION":
                continue
            normalized = (row["OP Type"] + " " + row["Op Name"]).lower().replace("_", "")
            collective = next((name for name in COLLECTIVES if name in normalized), "other")
            start = Decimal(row["Task Start Time(us)"].strip())
            duration = Decimal(row["Task Duration(us)"].strip())
            records[collective].append((start, start + duration))
    return {
        "repeat_interleave_mask_records": mask_count,
        "types": {name: {"records": len(intervals), "union_ms": float(interval_union(intervals) / 1000)}
                  for name, intervals in sorted(records.items())},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("original_rank0", "original_rank8", "candidate_rank0", "candidate_rank8"):
        parser.add_argument(label, type=Path)
    print(json.dumps({label: group_collectives(source) for label, source in vars(parser.parse_args()).items()},
                     indent=2))
