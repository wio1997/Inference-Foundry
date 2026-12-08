"""Restage the same-node packed Prefill model with the 140-token YoCo tail."""

import json
from pathlib import Path
import shutil
import sys

from prepare_physical_ca_model import BASE_OVERLAY_SHA, hash_file, prepare_launcher, replace_once, verify


def prepare(baseline, destination):
    verify(baseline / "packed-overlay.sha256", BASE_OVERLAY_SHA)
    launch = prepare_launcher(baseline / "run_retained_formal.sh")
    launch = replace_once(
        launch, "    -e DEEPINFER_TASK18_PHYSICAL_CA=1\n",
        "    -e DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact\n"
        "    -e DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140\n",
    )
    launch = replace_once(launch, "active-deepinfer-task18-physical-ca.txt", "active-deepinfer-task18-packed-yoco140.txt")
    launch = replace_once(launch, " - physical-ca-packed --input-tokens", " - packed-yoco140 --input-tokens")
    shutil.copytree(baseline, destination, symlinks=True)
    shutil.copy2(Path(__file__).with_name("seed_physical_ca.py"), destination)
    script = destination / "run_yoco140_formal.sh"
    script.write_text(launch)
    record = {
        "base_packed_overlay_sha256": BASE_OVERLAY_SHA,
        "original_launcher_sha256": hash_file(baseline / "run_retained_formal.sh"),
        "candidate_launcher_sha256": hash_file(script),
        "yoco_prefill_truncation_mode": "compact",
        "yoco_prefill_keep_tokens": 140,
    }
    (destination / "model-overlay.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    prepare(*(Path(arg).resolve() for arg in sys.argv[1:]))
