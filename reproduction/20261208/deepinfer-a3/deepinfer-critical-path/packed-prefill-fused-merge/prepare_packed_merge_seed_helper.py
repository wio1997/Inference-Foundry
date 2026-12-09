"""Bind the compile-cache handoff to the measured Packed Prefill merge."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE_HELPER = "66217b8af199ad81dafeab55fa3c3326f530853ede77f114189092a345c6a03f"
BASE_OVERLAY = "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285"
MERGE_OVERLAY = "a514633f14a1107db180391a4ba6dd66c13ef457f83d54c621b5e52e85727521"

OLD = '''    for run in (source, destination):
        if digest(run / "packed-overlay.sha256") != manifest["base_packed_overlay_sha256"]:
            raise ValueError("The underlying packed Prefill overlay has changed")
'''
NEW = f'''    if manifest["base_packed_overlay_sha256"] != "{BASE_OVERLAY}":
        raise ValueError("Unexpected qualified model overlay")
    if digest(source / "packed-overlay.sha256") != "{BASE_OVERLAY}":
        raise ValueError("Unexpected source Packed Prefill overlay")
    if digest(destination / "packed-overlay.sha256") != "{MERGE_OVERLAY}":
        raise ValueError("Unexpected Packed Prefill merge overlay")
'''


def prepare(source, candidate):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE_HELPER:
        raise ValueError("Unexpected original compile-cache helper")
    code = raw.decode()
    if code.count(OLD) != 1:
        raise ValueError("Expected one source and destination overlay check")
    rendered = code.replace(OLD, NEW)
    compile(rendered, str(candidate), "exec")
    with candidate.open("x") as output:
        output.write(rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    prepare(**vars(parser.parse_args()))
