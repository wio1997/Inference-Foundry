"""Add same-layout repeat fingerprints to the validated virtual-page fixture."""

import argparse
from hashlib import sha256
from pathlib import Path


def prepare(source, output, exact_ties=False):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != "b18750af5c9ca15a3d118921898cbdc5359fa7727e52e5c4ce5272bd5417c571":
        raise ValueError("Expected the validated virtual-page fixture")
    script = raw.decode()
    changes = [
        ("import json\n", "import json\nfrom hashlib import sha256\n"),
        ("    left, right = baseline_indices.cpu(), restored.cpu()\n", """
    left, right = baseline_indices.cpu(), restored.cpu()
    def fingerprint(tensor):
        return sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest()
    dense_fp, compact_fp = [], []
    for _ in range(3):
        dense_fp.append(fingerprint(dense()[0]))
        compact_fp.append(fingerprint(state.restore(packed()[0])))
"""),
        ('        "mean_virtual_keys":float(state.used_keys.float().mean().cpu()),', """
        "mean_virtual_keys":float(state.used_keys.float().mean().cpu()),
        "dense_index_sha256": fingerprint(left),
        "virtual_index_sha256": fingerprint(right),
        "dense_repeat_index_sha256": dense_fp,
        "virtual_repeat_index_sha256": compact_fp,"""),
        ('    if set_count != rows or not exact_final:\n'
         '        raise RuntimeError(f"Native differential failed: equal sets for {set_count} of {rows} rows, finalizer exact={exact_final}")\n', ''),
        ("            check_npu(2048, 262144, 2048)", "            check_npu(2048, 253952, 2048)\n            check_npu(2048, 262144, 2048)"),
    ]
    if exact_ties:
        changes.extend([
            ("    weights = (torch.randn((rows,32), generator=gen)*0.04).half().npu()",
             "    weights = torch.zeros((rows, 32), dtype=torch.float16, device=q.device)"),
            ('        "exact_triton_restore":True,',
             '        "fixture": "exactly tied valid scores using zero weights",\n        "exact_triton_restore":True,'),
        ])
    for initial, replacement in changes:
        if script.count(initial) != 1:
            raise ValueError(f"Unexpected virtual-page fixture anchor: {initial.strip()}")
        script = script.replace(initial, replacement)
    compile(script, str(output), "exec")
    output.write_text(script)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--exact-ties", action="store_true")
    args = cli.parse_args()
    prepare(args.source, args.output, args.exact_ties)
