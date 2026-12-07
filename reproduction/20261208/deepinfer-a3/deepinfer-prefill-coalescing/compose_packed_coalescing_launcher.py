"""Combine the measured packed launcher with the verified coalescing mounts."""

import argparse
import hashlib
from pathlib import Path


PACKED_SHA = "078322f06936fc19d0c9bdc6d457d2445e7ff26b5ce9bdfa1b531fba8518002e"
COALESCING_SHA = "edd2b701786bd4f8579d92fc1e11db31bfef13daba97eaa42bcdb6fe8aecdc4e"


def read_pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected launcher digest for {path.name}")
    return raw.decode()


def insert(text, anchor, content):
    if text.count(anchor) != 1:
        raise ValueError(f"Expected one launcher anchor: {anchor.strip()}")
    return text.replace(anchor, content + "\n" + anchor)


def compose(packed, coalescing):
    session_start = coalescing.index("coalescing_bundle=")
    session_end = coalescing.index("prefill_overlay=", session_start)
    setup = coalescing[session_start:session_end].rstrip()
    setup = setup.replace(
        "coalescing_mount=(-e DEEPINFER_PREFILL_COALESCE_POLLS=4",
        '[[ "${TASK18_DEEPINFER_PREFILL_COALESCE_POLLS:-}" =~ ^(0|4)$ ]]\n'
        '  coalescing_mount=(-e "DEEPINFER_PREFILL_COALESCE_POLLS=$TASK18_DEEPINFER_PREFILL_COALESCE_POLLS"',
    )
    packed = insert(packed, "\nprefill_overlay=", "\n" + setup)
    packed = insert(
        packed, 'test -s "$benchmark_runner"',
        '[[ -n "$coalescing_bundle" && "$mode" == formal ]]\n'
        'run_pointer="$launcher_dir/arm-$TASK18_DEEPINFER_PREFILL_COALESCE_POLLS.path"',
    )
    mount = '"${prefill_mount[@]}" "${packed_mount[@]}" "${forward_mount[@]}" "${yoco_env[@]}"'
    if packed.count(mount) != 1:
        raise ValueError("Expected one Docker mount list")
    packed = packed.replace(mount, mount + ' "${coalescing_mount[@]}"')

    start = coalescing.index('    if [[ -n "${DEEPINFER_PREFILL_COALESCE_POLLS:-}" ]]')
    stop = coalescing.index("    exec python3", start)
    return insert(packed, "    exec python3", coalescing[start:stop].rstrip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("packed_launcher", "coalescing_launcher", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    packed = read_pinned(args.packed_launcher, PACKED_SHA)
    coalescing = read_pinned(args.coalescing_launcher, COALESCING_SHA)
    with args.output.open("x") as output:
        output.write(compose(packed, coalescing))
