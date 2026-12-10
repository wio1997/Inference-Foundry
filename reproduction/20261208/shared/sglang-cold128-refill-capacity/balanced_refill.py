"""Use fresh spare capacity within, and never across, a round-robin cycle."""
import json
import os
from pathlib import Path
import time

ENABLE = os.environ.get('SGLANG_BALANCED_REFILL_ROUTE') == '1'
AUDIT = os.environ.get('SGLANG_BALANCED_REFILL_AUDIT')

class RefillRouter:
    def __init__(self, max_age_s=1.0):
        self.max_age_s = max_age_s
        self.remaining = set()
        self.active = ()
        self.last_dispatch = {}

    def pick(self, preferred, active, loads, now):
        # Active membership changes follow the native policy and start a fresh cycle.
        current = tuple(active)
        if current != self.active:
            self.active = current
            self.remaining = set(current)
            self.last_dispatch.clear()
        if not self.remaining:
            self.remaining = set(active)
        start = current.index(preferred)
        order = tuple(rank for rank in current[start:]+current[:start] if rank in self.remaining)
        fallback = order[0]

        snapshots = {load.dp_rank:load for load in loads}
        def usable(slot):
            load = snapshots.get(slot)
            if load is None:
                return None
            if not 0 <= now - load.timestamp <= self.max_age_s:
                return None
            if load.timestamp <= self.last_dispatch.get(slot, float('-inf')):
                return None
            if load.max_running_requests <= 0:
                return None
            return load

        chosen = fallback
        original = usable(fallback)
        reason = 'cycle_round_robin'
        if original is not None and original.num_running_reqs + original.num_waiting_reqs >= original.max_running_requests:
            for slot in order[1:]:
                peer = usable(slot)
                if peer is not None and peer.num_waiting_reqs == 0 and peer.num_running_reqs < peer.max_running_requests:
                    chosen = slot
                    reason = 'fresh_spare_within_cycle'
                    break
        # A previous-cycle dispatch may have consumed the last credit before the
        # fallback worker could report it. Keep the assignment within this cycle.
        if original is None and self.last_dispatch:
            previous = max(self.last_dispatch, key=self.last_dispatch.get)
            last_load = snapshots.get(fallback)
            if (fallback == previous and last_load is not None
                    and 0 <= now - self.last_dispatch[previous] <= 2 * self.max_age_s
                    and 0 <= now - last_load.timestamp <= 5 * self.max_age_s
                    and last_load.max_running_requests > 0
                    and last_load.num_running_reqs + last_load.num_waiting_reqs >= last_load.max_running_requests):
                for slot in order[1:]:
                    peer = usable(slot)
                    if (peer is not None
                            and peer.num_running_reqs + peer.num_waiting_reqs + 2 <= peer.max_running_requests):
                        chosen = slot
                        reason = 'fresh_headroom_after_repeated_full'
                        break

        self.remaining.remove(chosen)
        self.last_dispatch[chosen] = now
        return chosen, fallback, reason

def route(controller, req, preferred, active):
    if not ENABLE or len(active) != 4:
        return preferred
    if not hasattr(controller, '_balanced_refill'):
        controller._balanced_refill = RefillRouter()
    router = controller._balanced_refill
    # Read the existing scheduler state. A stale worker report is not used as a credit.
    loads = controller.load_snapshot_reader.read_all()
    now = time.time()
    picked, fallback, reason = router.pick(preferred,active,loads,now)
    if AUDIT:
        row = {
            'wall': now, 'rid': req.rid, 'preferred': preferred,
            'cycle_fallback': fallback, 'selected': picked, 'reason': reason,
            'scheduler_loads': [
                {'dp': x.dp_rank,'timestamp': x.timestamp,'running': x.num_running_reqs,
                 'waiting': x.num_waiting_reqs,'max_running': x.max_running_requests}
                for x in loads
            ]
        }
        with Path(AUDIT).open('a') as output:
            output.write(json.dumps(row,separators=(',',':'))+'\n')
    return picked
