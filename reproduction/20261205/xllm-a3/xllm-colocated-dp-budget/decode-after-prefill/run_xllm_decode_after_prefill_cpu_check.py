"""Compile the fixture against the actual patched scheduler method."""

import argparse
import os
from pathlib import Path
import subprocess


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("stage", type=Path)
    arguments = parser.parse_args()
    stage = arguments.stage.resolve(strict=True)
    source = arguments.policy.read_text()
    start = source.index("void PrefillFirstPolicy::schedule(")
    end = source.index("\n}\n", start) + 3
    (stage / "prefill_first_policy_method.inc").write_text(source[start:end])
    fixture = Path(__file__).with_name("check_xllm_decode_after_prefill.cpp")
    executable = stage / "check_xllm_decode_after_prefill"
    subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(stage),
                    str(fixture), "-o", str(executable)], check=True)
    for value in ("0", "1"):
        environment = dict(os.environ, XLLM_COLOCATED_DECODE_AFTER_PREFILL=value)
        subprocess.run([str(executable)], env=environment, check=True)
