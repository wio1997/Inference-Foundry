"""Replay replica assignments against recorded EP16 FuseEP routing metadata."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


PEERS = 16
EXPERTS_PER_PEER = 25
LAYERS = 40


def owner(physical_id):
    return physical_id // EXPERTS_PER_PEER


def peer_counts(routes):
    return Counter(map(owner, routes))


def remap(routes, placement, preserve_peer):
    representatives = {}
    mapped = []
    for physical in routes:
        logical = placement[physical]
        key = (logical, owner(physical)) if preserve_peer else logical
        mapped.append(representatives.setdefault(key, physical))
    if not preserve_peer and max(peer_counts(mapped).values(), default=0) > max(
        peer_counts(routes).values(), default=0
    ):
        return routes
    return mapped


def load_samples(directory):
    epochs = {}
    for path in sorted(directory.glob("ep*-replay*.json")):
        raw = path.read_bytes()
        sample = json.loads(raw)
        rank, ordinal = sample["ep_rank"], sample["ordinal"]
        if not 0 <= rank < PEERS or not 0 <= ordinal < 6:
            raise ValueError(f"Unexpected EP rank or ordinal: {path.name}")
        expected = f"ep{rank:02d}-replay{ordinal:02d}.json"
        if path.name != expected:
            raise ValueError(f"Sample identity differs from filename: {path.name}")
        epoch = epochs.setdefault(ordinal, {})
        if rank in epoch:
            raise ValueError(f"Duplicate sample: {path.name}")
        epoch[rank] = sample
        sample["sample_sha256"] = hashlib.sha256(raw).hexdigest()
    return epochs


def active_routes(sample, layer):
    ids, active = sample["physical_ids"][layer], sample["active_rows"][layer]
    if len(ids) != len(active) or not 2 <= len(ids) <= 20:
        raise ValueError("Capture has inconsistent active rows")
    routes = []
    for row, live in zip(ids, active):
        if len(row) != 6 or type(live) is not bool:
            raise ValueError("Capture has inconsistent top-k width or mask")
        if live:
            if any(type(expert) is not int or not 0 <= expert < PEERS * EXPERTS_PER_PEER for expert in row):
                raise ValueError("Invalid physical expert in an active row")
            routes.extend(row)
    return routes


def summarize_layer(send_routes, placement):
    baseline = [row for routes in send_routes for row in routes]
    metrics = {}
    for name, preserve in (("sender_peak_guard", False), ("preserve_peer", True)):
        changed = [remap(routes, placement, preserve) for routes in send_routes]
        if preserve and any(peer_counts(a) != peer_counts(b) for a, b in zip(send_routes, changed)):
            raise AssertionError("Peer-preserving remap changed traffic")
        combined = [expert for routes in changed for expert in routes]
        if [placement[expert] for expert in combined] != [placement[expert] for expert in baseline]:
            raise AssertionError("Remap changed logical experts")
        metrics[name] = {
            "changed_senders": sum(a != b for a, b in zip(send_routes, changed)),
            "peak_receiver_rows": max(peer_counts(combined).values(), default=0),
            "physical_experts_active": len(set(combined)),
        }
    return {
        "total_routes": len(baseline),
        "peak_receiver_rows": max(peer_counts(baseline).values(), default=0),
        "physical_experts_active": len(set(baseline)),
        **metrics,
    }


def analyze(directory, placement_path, allow_unset_global_mode=False):
    placement_raw = placement_path.read_bytes()
    placement = json.loads(placement_raw)["physical_to_logical_map"]
    if len(placement) != LAYERS or any(
        len(layer) != PEERS * EXPERTS_PER_PEER or set(layer) != set(range(384)) for layer in placement
    ):
        raise ValueError("Expected fixed DSV4.1 EP16 expert placement")
    epochs = load_samples(directory)
    complete, rejected = [], []
    for ordinal, by_rank in epochs.items():
        samples = tuple(by_rank.values())
        if set(by_rank) != set(range(PEERS)):
            rejected.append({"ordinal": ordinal, "reason": "missing EP ranks", "ranks": sorted(by_rank)})
            continue
        rows = {tuple(sample["global_dp_rows"]) for sample in samples}
        modes = {sample["global_forward_mode"] for sample in samples}
        keys = {sample["graph_key"] for sample in samples}
        latest_start = max(sample["before_submit_monotonic_ns"] for sample in samples)
        earliest_end = min(sample["after_copy_monotonic_ns"] for sample in samples)
        valid_modes = modes == {"TARGET_VERIFY"} or (allow_unset_global_mode and modes == {None})
        if len(rows) != 1 or len(next(iter(rows))) != 4 or not valid_modes or len(keys) != 1 or latest_start >= earliest_end:
            rejected.append({"ordinal": ordinal, "reason": "inconsistent schedule or non-overlapping observations"})
            continue
        schedule = next(iter(rows))
        local_modes = {sample["forward_mode"] for sample in samples}
        if not local_modes <= {"TARGET_VERIFY", "IDLE"} or "TARGET_VERIFY" not in local_modes:
            rejected.append({"ordinal": ordinal, "reason": "local phases differ from target verify"})
            continue
        # With the fixed TP4 x DP4 sender mapping, each DP group's active rows
        # occur exactly once across that group's four EP senders.
        if any(
            sum(sum(by_rank[rank]["active_rows"][layer]) for rank in range(dp * 4, dp * 4 + 4)) != expected
            for layer in range(LAYERS) for dp, expected in enumerate(schedule)
        ):
            rejected.append({"ordinal": ordinal, "reason": "valid rows differ from the DP schedule"})
            continue
        layers = [
            summarize_layer([active_routes(sample, layer) for sample in samples], placement[layer])
            for layer in range(LAYERS)
        ]
        complete.append({
            "ordinal": ordinal,
            "global_dp_rows": schedule,
            "global_mode_in_source": next(iter(modes)),
            "graph_key": next(iter(keys)),
            "overlap_ns": earliest_end - latest_start,
            "sample_sha256_by_rank": {rank: sample["sample_sha256"] for rank, sample in by_rank.items()},
            "layers": layers,
        })
    return {
        "placement_sha256": hashlib.sha256(placement_raw).hexdigest(),
        "complete": complete,
        "rejected": rejected,
        "scope": "Diagnostic route simulation. All-rank windows require matching ordinal and graph key, "
                 "matching DP schedule and local verify phases, consistent masks and overlapping host intervals. "
                 "This does not measure device time.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_directory", type=Path)
    parser.add_argument("placement", type=Path)
    parser.add_argument("--allow-unset-global-mode", action="store_true",
                        help="Use with the pinned target-verify-only capture on runtimes that omit the global mode")
    args = parser.parse_args()
    print(json.dumps(analyze(args.capture_directory, args.placement, args.allow_unset_global_mode), indent=2))
