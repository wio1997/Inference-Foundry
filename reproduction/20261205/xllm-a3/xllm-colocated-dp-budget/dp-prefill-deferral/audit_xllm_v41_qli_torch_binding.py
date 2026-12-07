"""Read registered xLLM attention schemas in the pinned CPU-only image."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


KEYWORDS = ("lightning", "sparse_flash_mla", "sparseflashmla")


def audit(library):
    report = {"torch_version": torch.__version__, "sha256": hashlib.sha256(library.read_bytes()).hexdigest()}
    try:
        torch.ops.load_library(str(library.resolve()))
    except Exception as error:
        report.update(load_ok=False, error_type=type(error).__name__, error=str(error),
                      detail=str(error.__cause__ or error))
        return report
    matches = sorted({
        str(entry) for entry in torch._C._jit_get_all_schemas()
        if any(key in entry.name.lower() for key in KEYWORDS)
    })
    report.update(load_ok=True, registered_attention_schemas=matches)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.library), indent=2))
