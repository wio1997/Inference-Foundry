"""Apply exact direct KV packing to the selected 64-query-row cold128K arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


BASE_PREFILL = "5865bd743ebb5d388f92568ab5c87149a91f09ed904c9c56ca1421366231d6e2"
BASE_OVERLAY = "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285"
KERNEL = "705707231a0fd80cc0ccb4d9788e8f55fe8517a02f19554820c86341b55804ec"
PREPARER = "c168a8b35d44935702a425d67009499f79a5e6d9f6f7313ab0be663868fa8555"
SEED = "66217b8af199ad81dafeab55fa3c3326f530853ede77f114189092a345c6a03f"


def sha(data):
    return sha256(data).hexdigest()


def stage(arm, probe):
    arm = arm.resolve(strict=True)
    original = arm / "attention_prefill_packed.py"
    target = arm / "packed-source/deepinfer/ascend_910c/ops/attention_prefill_packed.py"
    module = arm / "packed-source/packed_page_direct_gather.py"
    manifest = arm / "packed-overlay.sha256"
    seed = arm / "seed_physical_ca.py"
    template = probe / "prepare_packed_direct_gather.py"
    if any(p.resolve(strict=True) != p for p in (original, target, manifest, seed)):
        raise ValueError("The writable launcher must be a private stage")
    if module.exists() or module.parent.resolve(strict=True) != module.parent:
        raise ValueError("Unexpected direct KV kernel mount")
    before = original.read_bytes()
    kernel = (probe / module.name).read_bytes()
    if (sha(before), sha(manifest.read_bytes()), sha(kernel), sha(template.read_bytes()),
            sha(seed.read_bytes())) != (BASE_PREFILL, BASE_OVERLAY, KERNEL, PREPARER, SEED):
        raise ValueError("The qualified cold128K or device-tested kernel inputs changed")
    if target.read_bytes() != before:
        raise ValueError("The qualified attention module differs from its declared overlay")

    render = run_path(str(template))["render"]
    render.__globals__["BASE_SHA"] = BASE_PREFILL
    candidate = render(before)
    if candidate.count("_CHUNK_ROWS = 64") != 1:
        raise ValueError("Cold128K must preserve its qualified query tile")
    compile(candidate, target.name, "exec")
    candidate = candidate.encode()
    changed = sha(candidate)
    required = [(arm / "attention_backend.py", sha((arm / "attention_backend.py").read_bytes())),
                (original, changed), (target, changed), (module, KERNEL)]
    overlay = "".join(f"{value}  {p.relative_to(arm).as_posix()}\n" for p, value in required).encode()
    overlay_sha = sha(overlay)
    helper = seed.read_text()
    old = '''    for run in (source, destination):
        if digest(run / "packed-overlay.sha256") != manifest["base_packed_overlay_sha256"]:
            raise ValueError("The underlying packed Prefill overlay has changed")
'''
    new = f'''    if manifest["base_packed_overlay_sha256"] != "{BASE_OVERLAY}":
        raise ValueError("Unexpected cold128K checkpoint overlay")
    if digest(source / "packed-overlay.sha256") != "{BASE_OVERLAY}":
        raise ValueError("Unexpected qualified 64-row source overlay")
    if digest(destination / "packed-overlay.sha256") != "{overlay_sha}":
        raise ValueError("Unexpected 64-row direct-gather destination overlay")
'''
    if helper.count(old) != 1:
        raise ValueError("Unexpected physical-cache handoff helper")
    helper = helper.replace(old, new, 1)
    compile(helper, seed.name, "exec")
    original.write_bytes(candidate)
    target.write_bytes(candidate)
    module.write_bytes(kernel)
    manifest.write_bytes(overlay)
    seed.write_text(helper)
    return {"query_rows": 64, "base_overlay_sha256": BASE_OVERLAY,
            "candidate_overlay_sha256": overlay_sha, "candidate_prefill_sha256": changed, "kernel_sha256": KERNEL}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path)
    parser.add_argument("probe", type=Path)
    print(json.dumps(stage(**vars(parser.parse_args())), indent=2))
