"""Bind the primary host's raw vLLM export to its completed version audit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


IMAGE = "sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30"


def export(job, exporter):
    assert (job / "comparison.exit").read_text().strip() == "0"
    profile = json.loads((job / "arm/preflight.json").read_bytes())
    versions = json.loads((job / "image-runtime-versions.json").read_bytes())
    assert profile["candidate_image_id"] == IMAGE and versions["vllm-ascend"] == "0.34.0rc1"
    audited = json.loads((job / "version-audit.log").read_bytes())
    assert audited["eight_raw_request_phases_verified"]
    runtime = job / "arm/foundry-runs/spec4/runtime"
    accepted, = (runtime / "results/vllm").glob("*/accepted_phases.json")
    digest = sha256(accepted.read_bytes()).hexdigest()
    assert digest == audited["vllm_034_receipt_sha256"]
    raw = subprocess.check_output([
        sys.executable, "-B", str(exporter), str(accepted.parent), "--reference-tools",
        str(runtime), "--engine", "vllm",
    ])
    assert sha256(accepted.read_bytes()).hexdigest() == digest
    data = json.loads(raw)
    assert data["full4_verified"] and len(data["phases"]) == 8
    data["accepted_phases_sha256"] = digest
    data["image_id"] = IMAGE
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("exporter", type=Path)
    print(json.dumps(export(**vars(parser.parse_args())), indent=2))
