"""Render the known 910C single-device launcher for the selected cold-64K arm."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copy2


OLD_LAUNCHER = "e51d10cb787e5451509c5009ceb1513bfdd6065a026aae2269bd06ce2616bf5e"
OLD_PROBE = "1e66a0901828f30b992970385709bc77d6a529bab99bdf1f79333403c010620d"


def stage(existing, output):
    launcher = (existing / "run_deepinfer_packed_prefill_fused_merge_probe.sh").read_bytes()
    helper = existing / "probe_deepinfer_packed_prefill_fused_merge.py"
    if sha256(launcher).hexdigest() != OLD_LAUNCHER or sha256(helper.read_bytes()).hexdigest() != OLD_PROBE:
        raise ValueError("The known 910C launcher or probe fixture changed")
    changes = {
        "waiting-guarded-cold256": "waiting-cold64-128-rows",
        "$previous/trial.exit": "$previous/pacing.exit",
        "$previous/trial.pid": "$previous/pacing.pid",
        "$previous/native-cold256-sqlite.json": "$previous/native-cold64.json",
        "$previous/active-run.path": "$previous/arm/active-run.path",
        "$previous/attention_prefill_packed.py": "$previous/arm/attention_prefill_packed.py",
        "$previous/packed-source": "$previous/arm/packed-source",
        "prepare_deepinfer_packed_prefill_fused_merge.py": "prepare_packed_direct_gather.py",
        "running-packed-prefill-fused-merge": "running-packed-prefill-direct-gather",
        "probe_deepinfer_packed_prefill_fused_merge.py": "probe_deepinfer_packed_direct_gather.py",
        'docker run --rm --runtime ascend': 'docker run --rm --name "task18-direct-gather-${job##*.}" --runtime ascend',
    }
    text = launcher.decode()
    for before, after in changes.items():
        if before not in text:
            raise ValueError(f"Missing source anchor: {before}")
        text = text.replace(before, after)
    destination = output / "run_packed_direct_gather_probe.sh"
    destination.write_text(text)
    copy2(helper, output / helper.name)
    paths = [destination, *(p for p in output.glob("*.py"))]
    (output / "inputs.sha256").write_text("".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(paths)
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("existing", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
