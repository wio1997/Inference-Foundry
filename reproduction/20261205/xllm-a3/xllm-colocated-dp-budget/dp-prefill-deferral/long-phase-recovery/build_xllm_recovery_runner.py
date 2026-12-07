"""Build a private launcher that can repeat missing xLLM benchmark tiers."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path


BASE_RUNNER = "b156bcb0d6852b708543d28afa4f352f221b5adbab5d38670a039d2b2fa43224"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one launcher match: {old}")
    return source.replace(old, new, 1)


def build(original):
    best = replace_once(
        original,
        'root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)',
        '''driver=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -- "${TASK18_XLLM_RECOVERY_ROOT:?Pinned task runtime root required}")
phase_seconds=${TASK18_XLLM_RECOVERY_PHASE_SECONDS:?Explicit phase limit required}
campaign_seconds=${TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS:?Explicit campaign limit required}
[[ "$phase_seconds" =~ ^[0-9]+$ && "$campaign_seconds" =~ ^[0-9]+$ ]]
((phase_seconds >= 5400 && phase_seconds <= 14400 && campaign_seconds >= phase_seconds && campaign_seconds <= 57600))
'''.rstrip(),
    )
    best = replace_once(
        best,
        '  -v "$root:$root:ro" -v "$run:$run" -v "$model:/model:ro" "${python_overlays[@]}" -w "$candidate" \\',
        '''  -v "$root:$root:ro" -v "$run:$run" -v "$model:/model:ro" "${python_overlays[@]}" -w "$candidate" \\
  -v "$driver/launch_xllm_pr2844_ranks.sh:$root/launch_xllm_pr2844_ranks.sh:ro" \\
  -v "$driver/prepare_xllm_context.py:$root/prepare_xllm_context.py:ro" \\''',
    )
    return replace_once(
        best,
        '--campaign-seconds 43200 --phase-seconds 5400',
        '--campaign-seconds "$campaign_seconds" --phase-seconds "$phase_seconds"',
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base_runner", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    raw = args.base_runner.read_bytes()
    if sha256(raw).hexdigest() != BASE_RUNNER:
        raise ValueError("Recovery runner requires the actually launched baseline script")
    with args.out.open("x") as dst:
        dst.write(build(raw.decode()))
