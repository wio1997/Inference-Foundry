"""Reproduce the frozen selection before accepting one measured replacement."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


def read(path):
    return json.loads(path.read_text())


def compare_order_independent(a, b):
    if {k: v for k, v in a.items() if k != "qualified_replacements"} != {
        k: v for k, v in b.items() if k != "qualified_replacements"
    }:
        raise ValueError("Frozen receipt calculation differs from the selected matrix")
    order = lambda rows: sorted(json.dumps(row, sort_keys=True) for row in rows)
    if order(a.get("qualified_replacements", [])) != order(b.get("qualified_replacements", [])):
        raise ValueError("Frozen replacement history differs from the selected matrix")


def replay(matrix, calculator, roots, replacement_role=None, replacement=None):
    previous = read(matrix)
    histories = previous.get("qualified_replacements", [])
    inventory = {}
    for root in roots:
        for file in root.rglob("*.json"):
            inventory.setdefault(file.name, []).append(file)
    base, changes = {}, {}
    for role, provenance in previous["provenance"].items():
        base[role], changes[role] = [], []
        replacements = {row["selected_receipt_file"] for row in histories if row["engine"] == role}
        for source in provenance:
            name = source["file"]
            matches = [path for path in inventory.get(name, ())
                       if sha256(path.read_bytes()).hexdigest() == source["sha256"]]
            if not matches:
                raise ValueError(f"Missing qualified source: {role} {name}")
            (changes if name in replacements else base)[role].append(matches[0])
    calculate = run_path(str(calculator))["summarize"]
    rebuilt = calculate(base, {role: paths for role, paths in changes.items() if paths})
    compare_order_independent(previous, rebuilt)
    if replacement_role is None:
        return previous

    if replacement is None or replacement_role not in changes:
        raise ValueError("Expected a named replacement receipt")
    changes[replacement_role].append(replacement)
    updated = calculate(base, {role: paths for role, paths in changes.items() if paths})
    new = [row for row in updated["qualified_replacements"] if row not in histories]
    if len(new) != 1 or new[0]["selected_receipt_file"] != replacement.name:
        raise ValueError("The candidate must replace exactly one input tier")
    updated["qualified_replacements"] = histories + new
    for old, current in zip(previous["profiles"], updated["profiles"]):
        if old["input_tokens"] != new[0]["input_tokens"] and old != current:
            raise ValueError("Applying one candidate changed other input tiers")
    return updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("calculator", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--replacement-role", choices=("xllm", "deepinfer", "fused_sglang"))
    parser.add_argument("--replacement", type=Path)
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2))
