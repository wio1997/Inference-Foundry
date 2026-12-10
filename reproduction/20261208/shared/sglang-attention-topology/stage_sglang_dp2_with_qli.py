"""Stage the DP2 topology and restore exact row-local QLI preparation for TP8."""

import argparse
import json
from pathlib import Path

from adapt_sglang_dp2_qli import stage as adapt_qli
from stage_sglang_cold32_dp2 import stage as stage_dp2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    topology = stage_dp2(args.control.resolve(strict=True), output)
    topology["qli_sources"] = adapt_qli(output)
    topology["rows_per_qli_partition"] = 2048
    topology["full_qli_rows_required_for_parity"] = 16384
    print(json.dumps(topology, indent=2))
