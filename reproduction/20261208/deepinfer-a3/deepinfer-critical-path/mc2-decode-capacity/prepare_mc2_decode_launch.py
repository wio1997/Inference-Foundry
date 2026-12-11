"""Reuse the pinned EP16 runtime and leases after the target graph job has exited."""

import argparse
from hashlib import sha256
from pathlib import Path


def prepare(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != "18a5f0bdefd0b1309dddedb89b147ecd8e13c24ea55cfbf552d10a83f13a884f":
        raise ValueError("Expected the verified DeepInfer decode graph runner")
    text = raw.decode()
    start = text.index('if [[ "$dispatch" == prefill ]]; then\n')
    end = text.index('source "$root/acquire_910c_node.sh"\n', start)
    terminal = '[[ $(cat "$preceding/trace.exit") == 0 && $(cat "$preceding/export.exit") == 0 ]]\n\n'
    text = text[:start] + terminal + text[end:]
    text = text.replace("task18-deepinfer-w8-decode-${stage##*.}", "task18-deepinfer-mc2-capacity-${stage##*.}")
    output.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    prepare(**vars(parser.parse_args()))
