"""Accept only the device-verified Packed index variant as a compile-seed child."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE_HELPER = "66217b8af199ad81dafeab55fa3c3326f530853ede77f114189092a345c6a03f"
BASE_OVERLAY = "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285"
CANDIDATE_OVERLAY = "01d7b5a17cc9605dcbd8be8d2335cd5e98a8050683b3c4d82a3d361115ea05d4"

OLD = """    for run in (source, destination):
        if digest(run / "packed-overlay.sha256") != manifest["base_packed_overlay_sha256"]:
            raise ValueError("The underlying packed Prefill overlay has changed")
"""
NEW = f"""    if manifest["base_packed_overlay_sha256"] != "{BASE_OVERLAY}":
        raise ValueError("Unexpected qualified model overlay")
    if digest(source / "packed-overlay.sha256") != "{BASE_OVERLAY}":
        raise ValueError("Unexpected source packed Prefill overlay")
    if digest(destination / "packed-overlay.sha256") != "{CANDIDATE_OVERLAY}":
        raise ValueError("Unexpected packed Prefill index-fusion child")
"""


def prepare(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE_HELPER:
        raise ValueError("Unexpected pinned helper")
    script = raw.decode()
    if script.count(OLD) != 1:
        raise ValueError("Expected one packed-overlay comparison")
    child = script.replace(OLD, NEW)
    compile(child, str(output), "exec")
    with output.open("x") as target:
        target.write(child)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    prepare(**vars(parser.parse_args()))
