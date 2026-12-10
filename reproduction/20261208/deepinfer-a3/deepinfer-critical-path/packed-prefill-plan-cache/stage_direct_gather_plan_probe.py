"""Derive the plan-cache probe from the measured direct-gather test vehicle."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copy2


INPUTS = {
    "run_packed_direct_gather_probe.sh": "84c3ca845936ff899a5ffa51b560afd4cea48ac9a6e336d7d4379a51969fd252",
    "probe_deepinfer_packed_prefill_fused_merge.py": "1e66a0901828f30b992970385709bc77d6a529bab99bdf1f79333403c010620d",
    "packed_page_direct_gather.py": "705707231a0fd80cc0ccb4d9788e8f55fe8517a02f19554820c86341b55804ec",
}


def stage(source, output):
    for name, expected in INPUTS.items():
        path = source / name
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Device probe preimage changed: {name}")
        if not name.endswith(".sh"):
            copy2(path, output / name)
            continue
        text = data.decode()
        for before, after in {
            "prepare_packed_direct_gather.py": "prepare_direct_gather_plan_cache.py",
            "probe_deepinfer_packed_direct_gather.py": "probe_direct_gather_plan_cache.py",
            "task18-direct-gather-": "task18-packed-plan-cache-",
            "running-packed-prefill-direct-gather": "running-packed-prefill-plan-cache",
        }.items():
            if text.count(before) != 1:
                raise ValueError(f"Unexpected device launcher anchor: {before}")
            text = text.replace(before, after, 1)
        (output / "run_direct_gather_plan_probe.sh").write_text(text)
    files = sorted([output / "run_direct_gather_plan_probe.sh", *output.glob("*.py")])
    (output / "inputs.sha256").write_text("".join(
        f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
