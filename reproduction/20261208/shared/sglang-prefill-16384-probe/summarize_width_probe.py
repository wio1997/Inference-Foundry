"""Verify all ranks and summarize the actual 910C component receipts."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

TP_EXT = "601ae0f13cc8f9326d0ac8c450d72cfdbc48d6b1074b28a4c61f101d46120b32"
EP_EXT = "c770f93b60054c0f10313f158a51f4e807c84a8ad39f78cbbfb9e16fa029db18"
OPAPI = "5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea"


def ranks(directory, pattern, count):
    paths = sorted(directory.glob(pattern))
    records = [json.loads(path.read_bytes()) for path in paths]
    assert sorted(row["rank"] for row in records) == list(range(count))
    return records


def timing(rows, arm, samples):
    per_rank = [list(samples(row, arm)) for row in rows]
    assert all(len(group) == 8 and all(math.isfinite(val) and val > 0 for val in group) for group in per_rank)
    return {"median_across_rank_medians_ms": median(map(median, per_rank)),
            "max_rank_median_ms": max(map(median, per_rank)), "ranks": len(per_rank),
            "samples_per_rank": 8}


def summarize(root):
    exits = list(root.rglob("*.exit"))
    assert len(exits) == 5 and all(p.read_text().strip() == "0" for p in exits)
    tp4, ep16 = root / "tp4", root / "ep16"
    qli = ranks(tp4 / "qli", "rank-*.json", 4)
    sparse = ranks(tp4 / "sparse", "rank-*.json", 4)
    assert all(row["torch_npu"] == "2.13.0" and row["extension_sha256"] == TP_EXT for row in qli + sparse)
    assert all((r["global_end"],r["total_rows"],r["local_rows"],r["ratio"]) == (262144,16384,4096,2)
               and r["correctness"] == {"mode_3_selected": True} for r in qli)
    assert all((r["prefix_end"],r["query_rows"],r["local_query_rows"],r["ratio"]) == (262144,16384,4096,2)
               and r["comparison_storage_bits"] is True for r in sparse)
    checks = [check for row in sparse for pair in row["compared_outputs"] for check in pair.values()]
    assert len(checks) == 16 and all(check == {"bitwise_equal": True, "max_abs_error": 0.0} for check in checks)
    ep = {}
    for case, name, senders, unsplit, split in ((4,"balanced",16,24590,[12336,12337]),
                                               (5,"skew",8,135166,[67569,67597])):
        rows = ranks(ep16, f"case-{case}-rank-*.json", 16)
        assert all(r["rows"] == 4096 and r["active_senders"] == senders and r["distribution"] == name and
                   r["capacity_unsplit"] == unsplit and r["capacity_by_split"] == split and
                   r["provider_sha256"] == OPAPI and r["binding_sha256"] == EP_EXT and r["torch_npu"] == "2.13.0" and
                   r["exact_expert_counts"] and
                   r["parity_unsplit_vs_split"] == {"storage_bits_equal": True, "max_abs": 0.0, "different_values": 0}
                   for r in rows)
        assert sum(r["rank_has_inputs"] for r in rows) == senders
        assert sum(r["received_routes"] for r in rows) == senders * 4096 * 6
        assert max(r["received_routes"] for r in rows) == unsplit
        arms = {}
        for arm in ("unsplit", "split"):
            samples = lambda row, key: (m["device_ms"] for m in row["arms"][key]["samples"])
            arms[arm] = timing(rows, arm, samples)
            arms[arm]["max_rank_peak_allocator_increment_mib"] = (
                max(row["arms"][arm]["torch_peak_increment_bytes"] for row in rows) / 2**20
            )
        ep[name] = {"exact_ranks": len(rows), "no_input_ranks": 16-senders, "one_call_route_capacity": unsplit,
                    "split_route_capacity": split, "arms": arms}
    return {"scope":"Native 910C component probes. Results cover component correctness and device timing.",
            "query_rows":16384, "query_prefix_endpoint":262144, "query_partition_rows":4096,
            "qli_mode3_tp4_exact_ranks":4, "qli_device":{arm:timing(
                qli,arm,lambda row,key: row["device_ms"]["3"][key]) for arm in ("full","sharded_with_gather")},
            "sparse_tp4_bitwise_compares":len(checks), "sparse_device":{arm:timing(
                sparse,arm,lambda row,key: (m["device_ms"] for m in row["timing"][key]))
                for arm in ("head_exchange","local_query","compact_return")},
            "ep16":ep, "native_sha256":{p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest()
                                          for p in sorted(root.rglob("*")) if p.is_file()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    print(json.dumps(summarize(parser.parse_args().native), indent=2, allow_nan=False))
