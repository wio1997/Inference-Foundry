"""Keep one stock arm and three replica variants on the same vendor receive bound."""

import argparse
from pathlib import Path


def stage(source, dest):
    text = source.read_text()
    changes = [
        ('ARMS = ("common", "replica_common", "replica_tight")',
         'ARMS = ("common", "cross_dp", "within_dp_single", "within_dp_split")'),
        ('    indices = {"common": before, "replica_common": after, "replica_tight": after}\n',
         '''    _, same_single, single_counts, single_plan = replay(path, data, records, counts, received, fixture_sha,
                                                         "within-dp-single")
    _, same_split, split_counts, split_plan = replay(path, data, records, counts, received, fixture_sha,
                                                     "within-dp-split")
    indices = {"common": before, "cross_dp": after,
               "within_dp_single": torch.tensor(same_single[rank], dtype=torch.int32, device=device),
               "within_dp_split": torch.tensor(same_split[rank], dtype=torch.int32, device=device)}
'''),
        ('zip(ARMS, (counts, balanced, balanced), strict=True)',
         'zip(ARMS, (counts, balanced, single_counts, split_counts), strict=True)'),
        ('    limits = {"common": max(received), "replica_common": max(received), "replica_tight": max(plan["after"])}\n',
         '''    if len({max(x["after"]) for x in (plan, single_plan, split_plan)}) != 1:
        raise ValueError("Expected a common cap among replica allocations")
    limits = {arm: max(received) for arm in ARMS}
'''),
        ('"balanced_received_count": plan["after"][rank],',
         '''"replica_received": {"cross_dp": plan["after"][rank], "within_dp_single": single_plan["after"][rank],
                                 "within_dp_split": split_plan["after"][rank]},'''),
    ]
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Unexpected topology replay anchor {before!r}")
        text = text.replace(before, after)
    compile(text, dest.name, "exec")
    dest.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    stage(**vars(parser.parse_args()))
