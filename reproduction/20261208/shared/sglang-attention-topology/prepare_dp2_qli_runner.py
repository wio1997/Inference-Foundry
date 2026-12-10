"""Retain the topology runner and change only its prepared QLI compatibility path."""

import argparse
from pathlib import Path

from prepare_sglang_dp2_runner import stage as stage_dp2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage_dp2(args.source, args.output)
    text = args.output.read_text()
    for before, after in (
        ("stage_sglang_cold32_dp2.py", "stage_sglang_dp2_with_qli.py"),
        ("running-cold32-attention-dp2", "running-cold32-attention-dp2-qli"),
        ("cold32-attention-dp2-qualified", "cold32-attention-dp2-qli-qualified"),
    ):
        if text.count(before) != 1:
            raise ValueError(f"Unexpected base topology runner anchor: {before}")
        text = text.replace(before, after, 1)
    args.output.write_text(text)
