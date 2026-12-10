"""Reuse the cold32K comparison entrance for the exact host replica trial."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE = "4360a398c42e165a8d26445552913dfd55bdef62a89efab235ce8ec72daca5de"


def stage(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE:
        raise ValueError("Unexpected qualified cold32K runner")
    script = raw.decode()
    left = script.index('python3 -B - "$probe/device.jsonl"')
    right = script.index("\nPY\n", left) + len("\nPY\n")
    replacement = r'''python3 -B - "$probe/device.jsonl" <<'PY'
import json,re,sys
from pathlib import Path
raw=Path(sys.argv[1]).read_text()
data=[]
for match in re.finditer(r'\{"(?:rank|placement_node)":',raw):
    try:
        row,_=json.JSONDecoder().raw_decode(raw[match.start():])
    except ValueError:
        continue
    data.append(row)
placement={str(r["placement_node"]):r["page_counts"] for r in data if "placement_node" in r}
assert set(placement)=={"0","4"} and all(list(placement[n])==[n] for n in placement)
for layout in ("uniform","hot"):
    rows=[row for row in data if row.get("layout")==layout]
    assert sorted(row["rank"] for row in rows)==list(range(16))
    assert all(row["bitwise_equal"] and row["lookups"]==196608 for row in rows)
    assert max(row["stream_ms"][1] for row in rows)<max(row["stream_ms"][0] for row in rows)
PY
'''
    script = script[:left] + replacement + script[right:]
    changes = {
        "stage_engram_lookup_formal.py": "stage_engram_replica_formal.py",
        "engram_lookup_rowloop.py": "engram_host_replica.py",
        "running-cold32-engram-rowloop": "running-cold32-engram-host-replica",
        "cold32-engram-rowloop-qualified": "cold32-engram-host-replica-qualified",
    }
    for before, after in changes.items():
        if script.count(before) != 1:
            raise ValueError(f"Unexpected runner anchor: {before}")
        script = script.replace(before, after, 1)
    output.write_text(script)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
