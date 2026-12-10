"""Read exact QLI shape families from the verified 128K replay kernel tables."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


QLI = "VllmAscendQuantLightningIndexerV2"
FIELDS = ("Input Shapes", "Input Formats", "Input Data Types", "Output Shapes", "Block Num", "Mix Block Num")


def summarize(receipt_path, table_path):
    raw = receipt_path.read_bytes()
    receipt = json.loads(raw)
    table_digest = sha256(table_path.read_bytes()).hexdigest()
    if table_digest != receipt["kernel_table_sha256"]:
        raise ValueError("QLI table does not match the profile receipt")
    if "raw_graphs" in receipt:
        device = str(receipt["rank"])
        graphs = receipt["raw_graphs"]
    else:
        device = str(receipt["device_id"])
        graphs = receipt["phases"]["execute_model"]["graphs"]
    model, = (str(graph["model_id"]) for graph in graphs if graph["kernel_count"] > 1000)
    groups = defaultdict(list)
    with table_path.open(newline="") as stream:
        table = csv.DictReader(stream)
        for row in table:
            if (row["Device_id"], row["Model ID"], row["Name"]) == (device, model, QLI):
                durations = Decimal(row["Duration(us)"].strip())
                assert durations.is_finite() and durations > 0
                groups[tuple(row[key] for key in FIELDS)].append(durations)
    assert sum(len(v) for v in groups.values()) == 8
    return {
        "device_id": int(device), "model_id": model,
        "graph_receipt_sha256": sha256(raw).hexdigest(), "kernel_table_sha256": table_digest,
        "operator": QLI,
        "scope": "原始导出列中的物理张量形状和每次设备耗时。缓存池大小不能代替实际有效 KV 长度。",
        "shape_groups": [
            {**dict(zip(FIELDS, fields)), "calls": len(durations),
             "median_kernel_ms": float(median(durations) / 1000),
             "summed_kernel_ms": float(sum(durations) / 1000)}
            for fields, durations in sorted(groups.items())
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_receipt", type=Path)
    parser.add_argument("kernel_table", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.graph_receipt, args.kernel_table), ensure_ascii=False, indent=2))
