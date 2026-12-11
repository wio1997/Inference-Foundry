"""Gate the DeepInfer single capture to the later part of the formal cold-64K phase."""

import argparse
import json
from pathlib import Path
from time import monotonic, sleep


def arm(job):
    deadline = monotonic() + 3000
    active = job / "arm/active-run.path"
    while monotonic() < deadline and not (job / "trace.exit").exists():
        if active.is_file() and active.read_text().strip():
            live = Path(active.read_text().strip())
            phases = live / "aisbench/phase_boundaries.jsonl"
            if phases.is_file():
                for entry in phases.read_bytes().split(b"\n")[:-1]:
                    row = json.loads(entry)
                    if (row["phase"], row["input_tokens"], row["stage"]) == ("formal", 65536, "before_CLI"):
                        folder = live / "target-profile"
                        folder.mkdir(exist_ok=True)
                        # First submit typically follows before_CLI by 10–20 s.
                        # The actual client-phase position is checked from this
                        # run's SQLite timestamps after completion.
                        ready = {"after_epoch_ns": round((row["wall_epoch_seconds"] + 144) * 1e9)}
                        pending = folder / "arm.next"
                        pending.write_text(json.dumps(ready) + "\n")
                        pending.replace(folder / "arm.json")
                        return ready
        sleep(1)
    raise RuntimeError("No live formal client window was available")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(arm(parser.parse_args().job), indent=2))
