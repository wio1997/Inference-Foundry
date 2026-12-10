"""Reuse the pinned 16-rank UVA launcher for the NUMA replica comparison."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copy2


INPUTS = {
    "run_engram_lookup_shared_probe.sh": "e2656d57cd1793db5a19cabfeb95cdf3b8e0a1c18ada0c258a70ef3e208cf899",
    "probe_engram_lookup_shared.py": "b768dba822c5439aefef3b65f2bb52819d1497026909843991d0db086654a801",
    "engram_lookup_rowloop.py": "6516f6599761dfcf718042ceaeade2385b42de901e3bb39581abaa921937deef",
}


def stage(source, output):
    for name, expected in INPUTS.items():
        original = source / name
        data = original.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected shared-table preimage: {name}")
        if not name.endswith(".sh"):
            copy2(original, output / name)
            continue
        text = data.decode()
        if text.count("probe_engram_lookup_shared.py") != 2 or text.count("task18-engram-lookup-shared-") != 1:
            raise ValueError("Unexpected shared-table launcher body")
        text = text.replace("probe_engram_lookup_shared.py", "probe_engram_lookup_replica.py")
        text = text.replace("task18-engram-lookup-shared-", "task18-engram-lookup-replica-")
        (output / "run_engram_lookup_replica_probe.sh").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
