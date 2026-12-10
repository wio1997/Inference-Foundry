"""Run one EP16 fixture, collecting worker failures before releasing its lease."""

import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep


WORLD_SIZE = 16


def run(script, args):
    children = {}
    deadline = monotonic() + 450
    settings = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT="29597",
                    WORLD_SIZE=str(WORLD_SIZE), LOCAL_WORLD_SIZE=str(WORLD_SIZE))
    try:
        for rank in range(WORLD_SIZE):
            environment = dict(settings, RANK=str(rank), LOCAL_RANK=str(rank))
            children[rank] = subprocess.Popen([sys.executable, "-Bu", str(script), *args], env=environment)
        while children:
            for rank, process in list(children.items()):
                status = process.poll()
                if status is None:
                    continue
                del children[rank]
                if status:
                    print(f"EP16 rank {rank} exited with status {status}", file=sys.stderr, flush=True)
                    return 1
            if monotonic() >= deadline:
                print(f"EP16 deadline expired with ranks {sorted(children)} still running", file=sys.stderr, flush=True)
                return 75
            if children:
                sleep(0.25)
    finally:
        for process in children.values():
            if process.poll() is None:
                process.terminate()
        deadline = monotonic() + 10
        for process in children.values():
            try:
                process.wait(timeout=max(0, deadline - monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return 0


def terminate(*_):
    raise SystemExit(143)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    sys.exit(run(Path(sys.argv[1]).resolve(strict=True), sys.argv[2:]))
