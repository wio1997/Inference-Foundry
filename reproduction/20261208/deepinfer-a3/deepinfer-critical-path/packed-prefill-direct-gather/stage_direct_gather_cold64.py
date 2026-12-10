"""Bind the tested direct-gather child and the qualified cold64K cache handoff."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


BASE_PREFILL = "b3b87be47960d141d25f649f59d5ffdc36fd85075bbe7c5d059222f61fbefb5a"
BASE_OVERLAY = "007c8d3e8be49d199aea2176c64483994303f4ce9b0737ba7f6f0252977fa968"
MODEL_OVERLAY = "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285"
CANDIDATE = "544e8e006378882a99d25db6458349cbd6947c68fe9eea11e8e441a4efa758bd"
KERNEL = "705707231a0fd80cc0ccb4d9788e8f55fe8517a02f19554820c86341b55804ec"
SEED = "bb0bc267da8d264553a718b94668f5f0373a93c2e58018b6aa78adefe9489541"


def digest(data):
    return sha256(data).hexdigest()


def stage(arm, probe):
    arm = arm.resolve(strict=True)
    original = arm / "attention_prefill_packed.py"
    mount = arm / "packed-source/deepinfer/ascend_910c/ops/attention_prefill_packed.py"
    seed = arm / "seed_physical_ca.py"
    manifest = arm / "packed-overlay.sha256"
    kernel = arm / "packed-source/packed_page_direct_gather.py"
    if any(p.resolve(strict=True) != p for p in (original, mount, seed, manifest)):
        raise ValueError("A staged source points outside its private path")
    if kernel.exists() or kernel.parent.resolve(strict=True) != kernel.parent:
        raise ValueError("The new kernel mount is not private")
    candidate = (probe / "candidate.py").read_bytes()
    kernel_data = (probe / kernel.name).read_bytes()
    if (digest(original.read_bytes()), digest(candidate), digest(kernel_data), digest(seed.read_bytes()),
            digest(manifest.read_bytes())) != (BASE_PREFILL, CANDIDATE, KERNEL, SEED, BASE_OVERLAY):
        raise ValueError("Unexpected pinned Prefill runtime, probe or seed")
    if mount.read_bytes() != original.read_bytes():
        raise ValueError("The original source mount differs from the declared overlay")
    entries = (
        (arm / "attention_backend.py", digest((arm / "attention_backend.py").read_bytes())),
        (original, CANDIDATE),
        (mount, CANDIDATE),
        (kernel, KERNEL),
    )
    overlay = "".join(f"{value}  {p.relative_to(arm).as_posix()}\n" for p, value in entries).encode()
    expected_child = digest(overlay)
    before = '''    for run in (source, destination):
        if digest(run / "packed-overlay.sha256") != manifest["base_packed_overlay_sha256"]:
            raise ValueError("The underlying packed Prefill overlay has changed")
'''
    after = f'''    if manifest["base_packed_overlay_sha256"] != "{MODEL_OVERLAY}":
        raise ValueError("Unexpected qualified model overlay")
    if digest(source / "packed-overlay.sha256") != "{BASE_OVERLAY}":
        raise ValueError("Unexpected 128-row source overlay")
    if digest(destination / "packed-overlay.sha256") != "{expected_child}":
        raise ValueError("Unexpected direct-gather destination overlay")
'''
    helper = seed.read_text()
    if helper.count(before) != 1:
        raise ValueError("Unexpected pinned cache helper body")
    helper = helper.replace(before, after, 1)
    compile(helper, seed.name, "exec")
    original.write_bytes(candidate)
    mount.write_bytes(candidate)
    kernel.write_bytes(kernel_data)
    manifest.write_bytes(overlay)
    seed.write_text(helper)
    return {"base_overlay_sha256": BASE_OVERLAY, "candidate_overlay_sha256": expected_child,
            "candidate_prefill_sha256": CANDIDATE, "kernel_sha256": KERNEL,
            "seed_helper_sha256": digest(helper.encode())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path)
    parser.add_argument("probe", type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
