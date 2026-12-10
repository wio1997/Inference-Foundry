"""Instrument the qualified cold128K control with the identical tail observers."""

import argparse
from hashlib import sha256
from pathlib import Path


SOURCE = "a54573a360da4e39ea40ce67623f2a7b42c7c6ba5e7d904c24ed22d99119ed75"


def stage(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Unexpected measured direct-tail runner")
    text = raw.decode()
    left = text.index("helper = seed.read_text()")
    right = text.index("\nPY\n", left)
    text = text[:left] + text[right + 1:]
    replacements = {
        "2e6a3af668f80651fd1856bd4a102c0db52c391d9a4bc3a516081183526dde63":
            "8688b3b24552e95f622190c123de2293cf299531e9d555f476a64a861a794143",
        "c5a44bac708bdbaa333f78b7f64d24756ff4bfffd7b7f7205ba7a7ab2b3b6b48":
            "b69e33835a55c79570b700c3a28a82db9e98c0062040fcbb04665128df15f4fb",
        "f7b5c45b76ff570af5edf922f6214b237d5d0e59feb0e01309bcdba7cebe9ca0":
            "66217b8af199ad81dafeab55fa3c3326f530853ede77f114189092a345c6a03f",
        ' "$launcher" arm/seed_physical_ca.py <<':
            ' "$launcher" <<',
        "source, output, seed = map(Path, sys.argv[1:])":
            "source, output = map(Path, sys.argv[1:])",
        "staging-cold128-direct-tail-trace": "staging-cold128-control-tail-trace",
        "running-cold128-direct-tail-diagnostic": "running-cold128-control-tail-diagnostic",
        "cold128-direct-tail-diagnostic-complete": "cold128-control-tail-diagnostic-complete",
        "arm/run_cold128_direct_trace.sh": "arm/run_cold128_control_trace.sh",
    }
    for before, after in replacements.items():
        if text.count(before) != 1:
            raise ValueError(f"Unexpected trace-stage anchor: {before}")
        text = text.replace(before, after, 1)
    output.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
