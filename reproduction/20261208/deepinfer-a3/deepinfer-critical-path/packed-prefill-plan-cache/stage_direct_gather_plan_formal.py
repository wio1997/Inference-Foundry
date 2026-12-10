"""Reuse the qualified cold64K launcher and bind the cached-plan child."""

import argparse
from hashlib import sha256
from pathlib import Path


FORMAL_INPUTS = {
    "stage_direct_gather_cold64.py": "c181f06ccbf0edd9b23054c58e90720c51f55b2d496496eef04202cc1a6d093d",
    "run_direct_gather_cold64.sh": "8365bc630e611719611e38b2764e10b482cfaf8a1e6c74f5c6e64ffc542276ca",
}


def read(source, name):
    raw = (source / name).read_bytes()
    if sha256(raw).hexdigest() != FORMAL_INPUTS[name]:
        raise ValueError(f"Unexpected cold64K launcher preimage: {name}")
    return raw.decode()


def edits(text, changes):
    for before, after in changes.items():
        if text.count(before) != 1:
            raise ValueError(f"Unexpected stage anchor: {before[:65]}")
        text = text.replace(before, after, 1)
    return text


def stage(source, output):
    code = read(source, "stage_direct_gather_cold64.py")
    changed = edits(code, {
        'BASE_PREFILL = "b3b87be47960d141d25f649f59d5ffdc36fd85075bbe7c5d059222f61fbefb5a"':
            'BASE_PREFILL = "544e8e006378882a99d25db6458349cbd6947c68fe9eea11e8e441a4efa758bd"',
        'BASE_OVERLAY = "007c8d3e8be49d199aea2176c64483994303f4ce9b0737ba7f6f0252977fa968"':
            'BASE_OVERLAY = "e313ecdf1d415c0ec18aec6ca24b44299ee9d70a7e9cbcbd60636e3864b4e97d"',
        'CANDIDATE = "544e8e006378882a99d25db6458349cbd6947c68fe9eea11e8e441a4efa758bd"':
            'CANDIDATE = "b34b31cdb29e72d30f596b981c865ec8bbdaf677f6b4911a5208385623ccfd97"',
        '''    if kernel.exists() or kernel.parent.resolve(strict=True) != kernel.parent:
        raise ValueError("The new kernel mount is not private")
''': '''    if kernel.resolve(strict=True) != kernel or digest(kernel.read_bytes()) != KERNEL:
        raise ValueError("The retained direct-gather kernel changed")
''',
        '''    entries = (
''': '''    tested_candidate = candidate
    needle = b"        _PLAN_LOCAL.entry = entry\\n"
    if candidate.count(needle) != 1:
        raise ValueError("Unexpected plan cache trace anchor")
    candidate = candidate.replace(needle, needle + (
        b"        if not getattr(_PLAN_LOCAL, 'reported', False):\\n"
        b"            print('TASK18 Packed Prefill plan cache active', flush=True)\\n"
        b"            _PLAN_LOCAL.reported = True\\n"
    ), 1)
    compile(candidate, "attention_prefill_packed.py", "exec")
    candidate_sha = digest(candidate)
    entries = (
''',
        "        (original, CANDIDATE),\n        (mount, CANDIDATE),":
            "        (original, candidate_sha),\n        (mount, candidate_sha),",
        "    kernel.write_bytes(kernel_data)\n": "",
        '"candidate_prefill_sha256": CANDIDATE,':
            '"candidate_prefill_sha256": candidate_sha, "tested_prefill_sha256": digest(tested_candidate),',
    })
    compile(changed, "stage_plan_cache_cold64.py", "exec")
    (output / "stage_plan_cache_cold64.py").write_text(changed)

    launcher = read(source, "run_direct_gather_cold64.sh")
    launcher = edits(launcher, {
        'label=task18.run=${probe##*/}': 'name=task18-packed-plan-cache-${probe##*.}',
        'r["exact_pages"] and r["bitwise_output_and_lse"]':
            'r["exact_output_and_lse"] and r["reuse_with_changed_lengths"] and r["isolated_by_stream"]',
        "c7f9e280caafb515e490c1aea00466fa283f53043c7f0f638775f51a6f903ad3":
            "c07d39b868bd0f0663f32cdf3007a0d119b9d85cc36804b50eb0d9ad9aad249a",
        "d38eb99edd148204a42cf575188ba9b0faddcb64c18d1798fb87993ef4b9ebc8":
            "563f57727fe5506fe0ddbe510a6ed481587437edcad45776b6a9c7007e496ee9",
        "stage_direct_gather_cold64.py": "stage_plan_cache_cold64.py",
        "staging-cold64-packed-direct-gather": "staging-cold64-packed-plan-cache",
        "starting-cold64-packed-direct-gather": "starting-cold64-packed-plan-cache",
        "cold64-packed-direct-gather-qualified": "cold64-packed-plan-cache-qualified",
        '''test -n "$(find "$run/triton" -type f -name '*_pack_pages_direct*.npubin' -print -quit)"''':
            '''grep -Fq "TASK18 Packed Prefill plan cache active" "$run/engine.log"''',
        "direct-gather-change.json": "plan-cache-change.json",
    })
    (output / "run_plan_cache_cold64.sh").write_text(launcher)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    stage(**vars(parser.parse_args()))
