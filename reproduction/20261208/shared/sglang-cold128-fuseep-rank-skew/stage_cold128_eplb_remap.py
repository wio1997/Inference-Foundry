"""Stage the fused replica remap as a separate uninstrumented scoring arm."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from bind_fuseep_eplb_remap import PIN, bind
from stage_cold128_fuseep_rank_skew import IMAGE, digest, prepare, read_manifest


DISPATCH = "/sgl-workspace/sglang/python/sglang/srt/eplb/expert_location_dispatch.py"
MODULE = "/sgl-workspace/sglang/python/fuseep_eplb_remap.py"
ENABLE = "SGLANG_TASK18_FUSED_EPLB=1"


def stage(reference, candidate, original, remap_source, placement=None):
    receipt = prepare(reference, candidate, placement=placement)
    launcher = candidate / "launch.sh"
    args = shlex.split(launcher.read_text())
    engine = args[-1]
    assert not any(DISPATCH in token or token == ENABLE for token in args)
    key = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan_path, = (Path(token.removeprefix(key)) for token in args if token.startswith(key))
    plan = candidate / "runtime" / plan_path.relative_to("/task")
    policy = json.loads(plan.read_bytes())
    assert policy["source_sha256"]["dispatch"] == PIN

    overlay = candidate / "eplb-remap-overlay"
    overlay.mkdir()
    dispatch, module = overlay / "expert_location_dispatch.py", overlay / "fuseep_eplb_remap.py"
    dispatch.write_bytes(bind(original.read_bytes()))
    copyfile(remap_source, module)
    policy["source_sha256"]["dispatch"] = digest(dispatch)
    plan.write_text(json.dumps(policy, indent=2) + "\n")

    offset = args.index(IMAGE)
    args[offset:offset] = ["-v", f"{dispatch}:{DISPATCH}:ro", "-v", f"{module}:{MODULE}:ro",
                           "-e", ENABLE, "-e", "SGLANG_TASK18_EPLB_TRACE=1"]
    assert args[-1] == engine
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (plan, dispatch, module, launcher, review):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    subprocess.run(["bash", "-n", launcher], check=True)
    return {**receipt, "candidate_launch_sha256": digest(launcher),
            "original_dynamic_dispatch_sha256": PIN, "fused_dynamic_dispatch_sha256": digest(dispatch),
            "remap_module_sha256": digest(module)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "original", "remap_source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--placement", type=Path)
    args = parser.parse_args()
    args = {key: value.resolve(strict=True) if value is not None else None for key, value in vars(args).items()}
    print(json.dumps(stage(**args), indent=2))
