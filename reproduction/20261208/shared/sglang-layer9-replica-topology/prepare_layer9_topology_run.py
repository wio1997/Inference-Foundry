"""Bind the verified launcher to the single recorded layer-9 shape."""

import argparse
from hashlib import sha256
from pathlib import Path


def prepare(source, dest):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != "b694f3271a26aa7e3fe0f304a802de6822720c9132e4962f8ca906a4c3cf0e11":
        raise ValueError("Expected the verified CANN 9.2 EP16 launcher")
    code = raw.decode()
    for before, after in (
        ("/probe/layer0-limited-fixture.json /probe/layer9-limited-fixture.json /probe/layer19-limited-fixture.json",
         "/probe/layer9-limited-fixture.json"), ("== 48", "== 16"),
    ):
        if code.count(before) != 1:
            raise ValueError(f"Unexpected launcher anchor {before!r}")
        code = code.replace(before, after)
    dest.write_text(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    prepare(**vars(parser.parse_args()))
