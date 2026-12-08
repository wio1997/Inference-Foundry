"""Allow one cross-cycle refill to a worker with a fresh free slot."""

import argparse
import hashlib
from pathlib import Path


EXPECTED = "e85083c8c667e8868575b59546cc25f4e43a5fd9dd358cde151427787396117b"


def update_once(code, source, replacement):
    if code.count(source) != 1:
        raise ValueError("The routing source no longer matches its preparation anchor")
    return code.replace(source, replacement, 1)


def render(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError("Unexpected round-robin refill source")
    code = data.decode()
    anchor = "        self.last_dispatch = {}\n"
    code = update_once(code, anchor, anchor + "        self.used_cross_cycle_spare = False\n")
    anchor = "            self.last_dispatch.clear()\n"
    code = update_once(code, anchor, anchor + "            self.used_cross_cycle_spare = False\n")
    anchor = "        if not self.remaining:\n            self.remaining = set(active)\n"
    code = update_once(code, anchor, anchor + "            self.used_cross_cycle_spare = False\n")
    anchor = """                    reason = 'fresh_spare_within_cycle'
                    break
        self.remaining.remove(chosen)
"""
    replacement = """                    reason = 'fresh_spare_within_cycle'
                    break
            if chosen == fallback and not self.used_cross_cycle_spare:
                # Refill a genuinely free worker once before finishing this cycle.
                # Keep the deferred worker's cycle credit and the fresh-report check.
                for slot in current[start:] + current[:start]:
                    if slot in self.remaining:
                        continue
                    peer = usable(slot)
                    if peer is not None and peer.num_waiting_reqs == 0 and peer.num_running_reqs < peer.max_running_requests:
                        chosen = slot
                        reason = 'fresh_spare_across_cycle'
                        self.used_cross_cycle_spare = True
                        break
        self.remaining.discard(chosen)
"""
    code = update_once(code, anchor, replacement)
    compile(code, path.name, "exec")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    code = render(args.source)
    with args.candidate.open("x") as stream:
        stream.write(code)
