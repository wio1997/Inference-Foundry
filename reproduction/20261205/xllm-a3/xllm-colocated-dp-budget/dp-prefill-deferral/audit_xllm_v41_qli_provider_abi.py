"""Check which xLLM provider entry points load in the pinned CANN image."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path


OPS = (
    "aclnnQuantLightningIndexerV2Va",
    "aclnnQuantLightningIndexerV2MetadataVa",
    "aclnnSparseFlashMla",
    "aclnnSparseFlashMlaMetadata",
    "aclnnXllmKernelQuantLightningIndexerV2Va",
    "aclnnXllmKernelQuantLightningIndexerV2MetadataVa",
    "aclnnXllmKernelSparseFlashMla",
    "aclnnXllmKernelSparseFlashMlaMetadata",
    "aclnnXllmKernelQuantLightningIndexer",
    "aclnnXllmKernelQuantLightningIndexerMetadata",
)


def audit(path):
    report = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    try:
        library = ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_LOCAL)
    except OSError as error:
        report.update(load_ok=False, error=str(error))
        return report
    report["load_ok"] = True
    report["exports"] = {
        entry: all(hasattr(library, symbol) for symbol in (entry, entry + "GetWorkspaceSize"))
        for entry in OPS
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.library), indent=2))
