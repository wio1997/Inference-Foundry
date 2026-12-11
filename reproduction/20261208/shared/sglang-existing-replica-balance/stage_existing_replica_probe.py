"""Reuse the verified device fixture and ABBA timings for three replica replay arms."""

import argparse
from hashlib import sha256
from pathlib import Path


SOURCE = "f33a02ecd038ce719ed873cd91143e256a7a4e79da456230545273c3405cde59"


def stage(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Expected the tested EP16 receive probe")
    text = raw.decode()
    replacements = [
        ('"""Compare identical EP16 dispatch work with group-wide and rank-local bounds."""',
         '"""Compare existing replica allocation with fixed and tightened dispatch bounds."""'),
        ('from rebuild_fuseep_route_fixture import EXPERTS, TOP_K, WORLD, restore_histogram',
         'from rebuild_fuseep_route_fixture import EXPERTS, TOP_K, WORLD\nfrom replica_replay_inputs import replay'),
        ('ORDER = ("common", "local", "local", "common", "local", "common", "common", "local")',
         'ARMS = ("common", "replica_common", "replica_tight")\nORDER = ARMS + ARMS[::-1] + ARMS + ARMS[::-1]'),
        ('    indices = torch.tensor(restore_histogram(records[rank]["histogram"], ROWS), dtype=torch.int32, device=device)\n',
         '''    original, alternate, balanced, plan = replay(path, data, records, counts, received, fixture_sha)
    before = torch.tensor(original[rank], dtype=torch.int32, device=device)
    after = torch.tensor(alternate[rank], dtype=torch.int32, device=device)
    indices = {"common": before, "replica_common": after, "replica_tight": after}
'''),
        ('    outputs = {mode: torch.zeros_like(hidden) for mode in ("common", "local")}\n',
         '    outputs = {mode: torch.zeros_like(hidden) for mode in ARMS}\n'),
        ('    expected = [counts[x] for x in range(rank * SLOTS, (rank + 1) * SLOTS)]\n'
         '    limits = {"common": max(received), "local": max(1, received[rank])}\n',
         '''    expected = {mode: [hist[x] for x in range(rank * SLOTS, (rank + 1) * SLOTS)]
                for mode, hist in zip(ARMS, (counts, balanced, balanced), strict=True)}
    limits = {"common": max(received), "replica_common": max(received), "replica_tight": max(plan["after"])}
'''),
        ('w13, w2, indices, s13', 'w13, w2, indices[mode], s13'),
        ('    for mode in ("common", "local"):\n', '    for mode in ARMS:\n'),
    ]
    for a, b in replacements:
        if text.count(a) != 1:
            raise ValueError(f"Unexpected source anchor {a!r}")
        text = text.replace(a, b, 1)
    text = text.replace("tolist() != expected", "tolist() != expected[mode]")
    text = text.replace('not torch.equal(outputs["common"], outputs["local"])',
                        'not all(torch.equal(outputs["common"], outputs[arm]) for arm in ARMS[1:])')
    text = text.replace('Rank-local limit', 'Existing-replica assignment')
    text = text.replace('"received_count": received[rank],',
                        '"received_count": received[rank], "balanced_received_count": plan["after"][rank],')
    compile(text, output.name, "exec")
    output.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "output"):
        parser.add_argument(key, type=Path)
    stage(**vars(parser.parse_args()))
