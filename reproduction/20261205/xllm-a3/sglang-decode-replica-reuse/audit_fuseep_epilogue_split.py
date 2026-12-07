"""Estimate each FuseEP expert split's load balance on verified EP16 samples."""

import argparse
from collections import Counter
import json
from pathlib import Path

from analyze_ep16_routes import EXPERTS_PER_PEER, LAYERS, PEERS, active_routes, analyze, load_samples


def summarize(capture, placement):
    verified = analyze(capture, placement, allow_unset_global_mode=True)
    raw = load_samples(capture)
    balance = {split: Counter() for split in range(1, EXPERTS_PER_PEER)}
    group_sizes = Counter()
    for sample in verified["complete"]:
        captures = raw[sample["ordinal"]]
        for layer in range(LAYERS):
            counts = Counter(
                expert for sender in captures.values() for expert in active_routes(sender, layer)
            )
            group_sizes.update(counts.values())
            for peer in range(PEERS):
                begin = peer * EXPERTS_PER_PEER
                live = [counts[expert] > 0 for expert in range(begin, begin + EXPERTS_PER_PEER)]
                total = sum(live)
                if not total:
                    continue
                first = 0
                for split, has_rows in enumerate(live[:-1], 1):
                    first += has_rows
                    second = total - first
                    balance[split]["larger_active_expert_partition_sum"] += max(first, second)
                    balance[split]["receiver_layer_windows"] += 1
                    balance[split]["two_nonempty_partitions"] += first > 0 and second > 0
    if not group_sizes:
        raise ValueError("No verified active expert groups")

    def balance_cost(item):
        split, value = item
        return value["larger_active_expert_partition_sum"], abs(2 * split - EXPERTS_PER_PEER), split

    best, _ = min(balance.items(), key=balance_cost)
    return {
        "scope": "Real route rows. Equal per-active-expert weights are a load-balance proxy, "
                 "without an estimate of epilogue latency, pipeline overlap or end-to-end throughput.",
        "windows": len(verified["complete"]),
        "rejected": verified["rejected"],
        "active_expert_group_rows": dict(sorted(group_sizes.items())),
        "original_split": EXPERTS_PER_PEER - 3,
        "candidate_split": best,
        "original_split_proxy": dict(balance[EXPERTS_PER_PEER - 3]),
        "candidate_split_proxy": dict(balance[best]),
        "per_split_larger_partition_sum": {
            split: value["larger_active_expert_partition_sum"] for split, value in balance.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("placement", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.capture, args.placement), indent=2))
