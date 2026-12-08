"""Restore verified provider paths and retain the tested YoCo AllToAll entry point."""

import argparse
import json
from pathlib import Path

from prepare_relocated_metadata_quality import digest, restore_manifest, restore_pointer


MOE_SHA = "f9884f0ad5f717fc803426adbdd1f168f98e34c6a88b84741202526ca2a90efb"
LAUNCH_SHA = "43ab5f5b8bd3212bcdd8111d359e19b836e0c62e631957cf06f2e03b99a2dd61"
ATTENTION_SHA = "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285"


def prepare(root):
    work = root / "deepinfer-pr285"
    host = restore_pointer(work, work / "host-runtime-moe-layout-ready.txt")
    flash = restore_pointer(work, work / "flashmla-runtime-ready.txt")
    dependencies = restore_pointer(work, work / "python-deps-ready.txt")
    provider = restore_pointer(work, root / "log/active-deepinfer-pr285-provider-binding-build.txt")
    for p in (host / "cpu-import.json", flash / "flash_mla/flash_mla_interface.py",
              dependencies / "tile_kernels/__init__.py", provider / "provider-abi-registration.json"):
        if not p.is_file():
            raise ValueError(f"Missing checked runtime input: {p.name}")
    restore_manifest(work, provider / "operator-archives.sha256")
    restore_manifest(work, host / "moe-layout.sha256")

    candidate = root / "candidate"
    for name, expected in (("moe_candidate.py", MOE_SHA), ("run_yoco140_alltoall_remaining.sh", LAUNCH_SHA),
                           ("packed-overlay.sha256", ATTENTION_SHA)):
        if digest(candidate / name) != expected:
            raise ValueError(f"A previously measured input changed: {name}")
    metadata = candidate / "model-overlay.json"
    summary = json.loads(metadata.read_bytes())
    if summary["rendered_moe_sha256"] != MOE_SHA:
        raise ValueError("The tested YoCo model receipt changed")
    summary["fixed_answer_profiles"] = [32768, 65536, 131072, 262144]
    metadata.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "moe_sha256": MOE_SHA, "launcher_sha256": LAUNCH_SHA,
        "packed_attention_manifest_sha256": ATTENTION_SHA,
        "verified_cold_input_profiles": summary["fixed_answer_profiles"],
        "compiled_seed_is_separate": True,
    }, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    prepare(args.root.resolve(strict=True))
