"""Add a guarded fusion to the pinned 256K virtual-page QLI wrapper."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


WRAPPER = "1142674ea25bee82d40a89370f69ea12c34155b8d87de37ce2f7ec5bcaac4293"
RESTORE = "e2ee9c1cdc6c82091ad3b8bd0c642d3303e17f72fa7bf9fe8d15e08f05c5c30d"
GUARD = "77011e499b629354fdfb752393c89aa6dc0c70d6e793559e97ae38e3b4a5d696"
SWITCH = "SGLANG_QLI_FUSED_CUTOFF_RESTORE"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"No unique anchor for {old[:88]!r}")
    return source.replace(old, new, 1)


def binding(source):
    assert digest(source) == WRAPPER
    text = source.read_text()
    text = replace_one(
        text, "        groups = []\n        if _CUTOFF_GUARD:\n",
        "        groups = []\n        local = None\n        if _CUTOFF_GUARD:\n",
    )
    text = replace_one(
        text, "                risky = unsafe_score_rows(selected).cpu()\n",
        f"""                fused = None
                if os.environ.get("{SWITCH}") == "1":
                    from qli_fused_cutoff_restore import fused_cutoff_restore

                    fused = fused_cutoff_restore(selected, state.logical)
                if fused is None:
                    risky = unsafe_score_rows(selected).cpu()
                else:
                    device_risky, local = fused
                    risky = device_risky.cpu()
""",
    )
    text = replace_one(
        text,
        """            selected = selected[..., :topk].contiguous()
        from sglang_qli_restore_virtual_indices import restore_virtual_indices
        local = restore_virtual_indices(selected, state.logical)
""",
        """            if local is None:
                selected = selected[..., :topk].contiguous()
        if local is None:
            from sglang_qli_restore_virtual_indices import restore_virtual_indices

            local = restore_virtual_indices(selected, state.logical)
""",
    )
    compile(text, str(source), "exec")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scored_qli", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    assert digest(args.scored_qli / "sglang_qli_restore_virtual_indices.py") == RESTORE
    assert digest(args.scored_qli / "qli_cutoff_guard.py") == GUARD
    output = args.destination
    output.mkdir()
    wrapper = output / "qli_virtual_pages.py"
    wrapper.write_text(binding(args.scored_qli / wrapper.name))
    print(json.dumps({
        "scope": "Keep the existing native QLI, four-row guard fallback and selected layout.",
        "reference_wrapper_sha256": WRAPPER,
        "reference_restore_sha256": RESTORE,
        "reference_guard_sha256": GUARD,
        "wrapper_sha256": digest(wrapper),
        "switch": SWITCH,
    }, indent=2))


if __name__ == "__main__":
    main()
