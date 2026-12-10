"""Adapt the pinned UVA device launcher for the real large-batch rank count."""

import argparse
from hashlib import sha256
from pathlib import Path


LAUNCHER_SHA = "1f8909b4de1326d2adea041f2c50e7d23669c14900977ee87b592fb1645719b2"


def stage(source, output):
    original = source.read_bytes()
    if sha256(original).hexdigest() != LAUNCHER_SHA:
        raise ValueError("Unexpected one-device UVA launcher")
    text = original.decode()
    edits = {
        "script=${4:-probe_engram_lookup_tiled.py}": "script=probe_engram_lookup_shared.py",
        "probe_engram_lookup_tiled.py|probe_engram_lookup_rowloop.py)": "probe_engram_lookup_shared.py)",
        "task18-engram-lookup-tile-": "task18-engram-lookup-shared-",
        "--cpus 4 --memory 8g": "--cpus 24 --memory 24g",
        "-e ASCEND_VISIBLE_DEVICES=0 ": "-e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 ",
        'exec python3 -Bu "/probe/$ENGRAM_PROBE_SCRIPT"': (
            'exec python3 -Bu -m torch.distributed.run --nproc-per-node=16 '
            '--master-addr=127.0.0.1 --master-port=29596 "/probe/$ENGRAM_PROBE_SCRIPT"'
        ),
    }
    for before, after in edits.items():
        if text.count(before) != 1:
            raise ValueError(f"Unexpected launcher anchor {before}")
        text = text.replace(before, after, 1)
    output.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
