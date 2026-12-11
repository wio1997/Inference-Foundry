"""Use frozen replica counts while preserving every reconstructed logical Top-6 row."""

from collections import Counter, defaultdict, deque
import json

from probe_fuseep_route_and_arrival import restore_with_placement


def replay(path, data, records, counts, received, fixture_sha, suffix="replica-plan"):
    plan = json.loads(path.with_name(f"layer-{data['layer']:02d}-{suffix}.json").read_bytes())
    if plan["fixture_sha256"] != fixture_sha or plan["before"] != received:
        raise ValueError("Replica plan is bound to a different fixture")
    placement = data["logical_placement_before"]
    quotas = defaultdict(deque)
    observed = counts.copy()
    for old, new, remaining in plan["physical_slot_moves"]:
        if placement[old] != placement[new] or remaining <= 0 or old // 25 == new // 25:
            raise ValueError("Replica plan changes logical identity or has a nonpositive cross-owner move")
        quotas[old].append([new, remaining])
        observed[old] -= remaining
        observed[new] += remaining
    if any(count < 0 for count in observed.values()):
        raise ValueError("Replica assignments exceed original routes")
    after = [sum(observed[i] for i in range(r * 25, (r + 1) * 25)) for r in range(16)]
    if after != plan["after"]:
        raise ValueError("Replica plan's owner totals are inconsistent")
    before_ids, after_ids = [], []
    for row in records:
        logical, original = restore_with_placement(row["histogram"], placement, row["active_rows"])
        rerouted = []
        for token in original:
            replacement = []
            for slot in token:
                queue = quotas.get(slot)
                if queue:
                    alternate, n = queue[0]
                    replacement.append(alternate)
                    if n == 1:
                        queue.popleft()
                    else:
                        queue[0][1] -= 1
                else:
                    replacement.append(slot)
            rerouted.append(replacement)
        if [[placement[s] for s in token] for token in rerouted] != logical:
            raise ValueError("Unexpected change in logical Top-6.")
        before_ids.append(original)
        after_ids.append(rerouted)
    if any(quotas.values()) or Counter(s for source in after_ids for token in source for s in token) != observed:
        raise ValueError("Replay does not implement the planned moves")
    return before_ids, after_ids, observed, plan
