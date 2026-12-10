"""Retain the measured cold32K workload and resource lease for the topology case."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE = "4360a398c42e165a8d26445552913dfd55bdef62a89efab235ce8ec72daca5de"


def stage(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE:
        raise ValueError("Unexpected known cold32K launcher")
    text = raw.decode()
    start = text.index('python3 -B - "$probe/device.jsonl"')
    end = text.index("\nPY\n", start) + len("\nPY\n")
    release = '''[[ -s "$probe/candidate.path" ]]
prior_stage=$(realpath -e -- "$(cat "$probe/candidate.path")")
[[ "$prior_stage" == "$probe/"* && $(cat "$prior_stage/formal.exit") == 0 ]]
[[ -z $(docker ps --filter "name=task18-sglang-batch-route-${prior_stage##*.}" --format '{{.Names}}') ]]
'''
    text = text[:start] + release + text[end:]
    for before, after in {
        '"$probe/probe.exit"': '"$probe/trial.exit"',
        'stage_engram_lookup_formal.py "$control" "$stage" engram_lookup_rowloop.py >engram-launch-review.json':
            'stage_sglang_cold32_dp2.py "$control" "$stage" >topology-launch-review.json',
        "running-cold32-engram-rowloop": "running-cold32-attention-dp2",
        "cold32-engram-rowloop-qualified": "cold32-attention-dp2-qualified",
    }.items():
        if text.count(before) != 1:
            raise ValueError(f"Unexpected trial launcher anchor: {before}")
        text = text.replace(before, after, 1)
    output.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
