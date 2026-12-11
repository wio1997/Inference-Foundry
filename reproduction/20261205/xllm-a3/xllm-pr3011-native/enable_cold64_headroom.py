"""Allow the existing 5.5 GiB headroom recipe to run the cold 64K profile."""

import argparse
from pathlib import Path
import subprocess


OLD = '"${profiles[0]}" =~ ^(131072|262144)$'
NEW = '"${profiles[0]}" =~ ^(65536|131072|262144)$'


def render(source, output):
    code = source.read_text()
    assert code.count(OLD) == 1
    assert "kv_cache_budget=5905580032" in code
    with output.open("x") as f:
        f.write(code.replace(OLD, NEW, 1))
    subprocess.run(["bash", "-n", str(output)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.source, args.output)
