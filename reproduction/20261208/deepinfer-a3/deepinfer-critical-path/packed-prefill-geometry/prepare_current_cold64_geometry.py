"""Reapply the measured 128-row Packed Prefill geometry to the current source."""

import argparse
import json
from hashlib import sha256
from pathlib import Path


PREFILL_SOURCE = "5865bd743ebb5d388f92568ab5c87149a91f09ed904c9c56ca1421366231d6e2"
SEED_SOURCE = "bb0bc267da8d264553a718b94668f5f0373a93c2e58018b6aa78adefe9489541"
BASE_OVERLAY = "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285"
MOUNTED_PREFILL = Path("packed-source/deepinfer/ascend_910c/ops/attention_prefill_packed.py")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected source anchor: {old.strip()}")
    return source.replace(old, new, 1)


def digest(raw):
    return sha256(raw).hexdigest()


def prepare(arm):
    arm = arm.resolve(strict=True)
    prefill = arm / "attention_prefill_packed.py"
    seed = arm / "seed_physical_ca.py"
    manifest = arm / "packed-overlay.sha256"
    for path in (prefill, seed, manifest, arm / MOUNTED_PREFILL):
        if path.resolve(strict=True) != path:
            raise ValueError(f"Cannot modify a nonlocal stage file: {path.name}")
    original = prefill.read_bytes()
    helper = seed.read_bytes()
    base = manifest.read_bytes()
    if (digest(original), digest(helper), digest(base)) != (PREFILL_SOURCE, SEED_SOURCE, BASE_OVERLAY):
        raise ValueError("The qualified ANY8 source, cache helper, or overlay changed")
    if (arm / MOUNTED_PREFILL).read_bytes() != original:
        raise ValueError("The active source tree and launcher overlay do not match")
    text = replace_once(original.decode(), "_CHUNK_ROWS = 64", "_CHUNK_ROWS = 128")
    text = replace_once(text, "    for start in range(0, rows, _CHUNK_ROWS):", """    page_capacity = min(rows, _CHUNK_ROWS) * pages_per_row
    page_index = torch.arange(page_capacity + 1, dtype=torch.int32, device=query.device)
    page_table = page_index[:-1].view(-1, 1)

    for start in range(0, rows, _CHUNK_ROWS):""")
    text = replace_once(text, """        index = torch.arange(page_count + 1, dtype=torch.int32, device=query.device)
        table = index[:page_count].view(-1, 1)""", """        index = page_index[:page_count + 1]
        table = page_table[:page_count]""")
    compile(text, str(prefill), "exec")
    candidate = digest(text.encode())
    backend = digest((arm / "attention_backend.py").read_bytes())
    new_manifest = (
        f"{backend}  attention_backend.py\n{candidate}  attention_prefill_packed.py\n"
        f"{candidate}  {MOUNTED_PREFILL.as_posix()}\n"
    ).encode()
    manifest_sha = digest(new_manifest)
    new_helper = replace_once(helper.decode(), '''    for run in (source, destination):
        if digest(run / "packed-overlay.sha256") != manifest["base_packed_overlay_sha256"]:
            raise ValueError("The underlying packed Prefill overlay has changed")
''', f'''    if manifest["base_packed_overlay_sha256"] != "{BASE_OVERLAY}":
        raise ValueError("Unexpected qualified model overlay")
    if digest(source / "packed-overlay.sha256") != "{BASE_OVERLAY}":
        raise ValueError("Unexpected qualified Packed Prefill source overlay")
    if digest(destination / "packed-overlay.sha256") != "{manifest_sha}":
        raise ValueError("Unexpected 128-row Packed Prefill overlay")
''')
    compile(new_helper, str(seed), "exec")
    prefill.write_text(text)
    (arm / MOUNTED_PREFILL).write_text(text)
    manifest.write_bytes(new_manifest)
    seed.write_text(new_helper)
    return {
        "base_prefill_sha256": PREFILL_SOURCE,
        "candidate_prefill_sha256": candidate,
        "base_overlay_sha256": BASE_OVERLAY,
        "candidate_overlay_sha256": manifest_sha,
        "cache_helper_sha256": digest(new_helper.encode()),
        "chunk_rows": 128,
        "page_index_reuse": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path)
    print(json.dumps(prepare(parser.parse_args().arm), indent=2))
