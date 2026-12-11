"""Reduce deterministic late-context QLI and SparseFlashMla TP4 samples."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ENDS = (131072, 262144)
WIDTHS = (8192, 12288)


def read(root,name):
    path = root / name
    status = path / "pipeline.exit"
    if not status.is_file() or status.read_text().strip() != "0":
        return None, {"case":name,"exit":int(status.read_text()) if status.is_file() else None}
    payloads = [(path/f"rank-{rank}.json").read_bytes() for rank in range(4)]
    rows = [json.loads(data) for data in payloads]
    assert [item["rank"] for item in rows] == list(range(4))
    pins = {key:rows[0][key] for key in ("extension_sha256","torch_npu","ratio")}
    assert pins["ratio"] == 2 and all(all(row[key]==value for key,value in pins.items()) for row in rows)
    return rows, {"case":name,"exit":0,"runtime":pins,"rank_receipts_sha256":[sha256(data).hexdigest() for data in payloads]}


def summary(root):
    traces = []
    for end in ENDS:
        rows, piece = read(root,f"qli.{end}")
        if rows is not None:
            assert all(row["global_end"]==end and row["total_rows"]==12288 and row["local_rows"]==3072 for row in rows)
            assert all(row["correctness"] == {"mode_3_selected":True} for row in rows)
            piece["same_integer_indices_ranks"] = len(rows)
            piece["slowest_rank_median_device_ms"] = {
                key:median(max(row["device_ms"]["3"][key][i] for row in rows) for i in range(8))
                for key in ("full","sharded_with_gather")
            }
        traces.append(piece)
        for width in WIDTHS:
            rows, piece = read(root,f"sparse.{end}.{width}")
            if rows is not None:
                assert all(row["query_rows"]==width and row["prefix_end"]==end for row in rows)
                assert all(row["local_query_rows"]==width//4 and row["comparison_storage_bits"] for row in rows)
                parity = {
                    tag: [sample[tag] for row in rows for sample in row["compared_outputs"]]
                    for tag in ("local_query","compact_return")
                }
                piece["full_output_storage_equal_trials"] = {
                    tag:{ "passed":sum(sample["bitwise_equal"] for sample in checks),
                          "samples":len(checks),"max_abs_error":max(x["max_abs_error"] for x in checks)}
                    for tag,checks in parity.items()
                }
                ms = {name:median(max(row["timing"][name][i]["device_ms"] for row in rows) for i in range(8))
                      for name in ("head_exchange","local_query","compact_return")}
                piece["slowest_rank_median_device_ms"] = ms
                piece["compact_device_ms_per_1024_query_tokens"] = ms["compact_return"]*1024/width
                piece["full_return_input_mib_outer_tp_rank"] = width*16*512*2/2**20
                piece["compact_return_input_mib_outer_tp_rank"] = width*2*1024*2/2**20
            traces.append(piece)
    return {"scope":"Two late causal endpoints on A3 TP4 at ratio 2. Actual QLI/SparseFlashMla and HCCL. "
                    "QLI uses deterministic INT8 operands. Sparse/compact includes real layer 19 WQ_B/WO_A with synthetic Q/KV. "
                    "Device time excludes expert dispatch and scheduling.",
            "cases":traces}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(json.dumps(summary(p.parse_args().root),indent=2,allow_nan=False))
