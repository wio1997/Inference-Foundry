"""Reuse the corrected QLI/MLA device lease for the nonconstant prefill test."""

import argparse
from pathlib import Path


def compose(source):
    start = source.index("        binding=/probe/native-build/task18_xllm_v41_attention.so")
    stop = source.index("    ' >device-probe.container.log", start)
    body = '''        python3 -B /probe/probe_native_prefill_mla_contract.py \\
            /probe/native-build/task18_xllm_v41_attention.so > /probe/native-mla.jsonl
'''
    return source[:start] + body + source[stop:]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corrected_device_runner", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as file:
        file.write(compose(args.corrected_device_runner.read_text()))
