"""Record plaintext bRPC counters at new phase boundaries of a live run."""

import argparse
import json
import os
import time
from pathlib import Path

from run_xllm_aisbench import read_xllm_counters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    evidence = run / 'aisbench'
    boundaries = evidence / 'phase_boundaries.jsonl'
    output = evidence / 'bRPC-counters-console.jsonl'
    with boundaries.open() as source, output.open('x', buffering=1) as destination:
        source.seek(0, os.SEEK_END)
        print(json.dumps({'observer_started': time.time(), 'first_offset': source.tell()}), file=destination)
        while True:
            offset = source.tell()
            line = source.readline()
            if not line.endswith('\n'):
                source.seek(offset)
                if (run / 'stop').exists():
                    return
                time.sleep(.2)
                continue
            event = json.loads(line)
            if event.get('stage') not in ('before_CLI', 'after_CLI'):
                continue
            observed_at = time.time()
            counters = read_xllm_counters()
            print(json.dumps({'phase_boundary': event, 'observation_started_at': observed_at,
                              'observation_finished_at': time.time(), 'counters': counters}), file=destination)


if __name__ == '__main__':
    main()
