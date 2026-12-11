"""Admit a qualified main-host xLLM cold-64K receipt into the selected matrix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


LENGTH = 65536
ROLE = "xllm"


def admit(matrix, receipt, binding, calculator, inventory, source_roots):
    old = json.loads(matrix.read_bytes())
    raw = receipt.read_bytes()
    qualified = json.loads(raw)
    route = json.loads(binding.read_bytes())
    assert route["target"] == "10-106" and route["controller_exit"] == 0
    assert route["normalized_receipt_sha256"] == sha256(raw).hexdigest()
    assert route["terminal_audit_sha256"] == qualified["terminal_audit_sha256"]
    assert qualified["engine"] == ROLE
    assert {(p["input_tokens"], p["phase"]) for p in qualified["phases"]} == {(LENGTH, "warmup"), (LENGTH, "formal")}
    quality, = qualified["fixed_answer_quality"]
    assert (quality["input_tokens"], quality["fixed_answer_exact"], quality["short_positive_controls_exact"]) == (LENGTH, 16, 2)

    lookup = run_path(str(inventory))
    base, chosen = lookup["sources"](old, source_roots)
    calculate = run_path(str(calculator))["summarize"]
    before = calculate(base, chosen)
    before["vllm_reference_version"] = old["vllm_reference_version"]
    assert lookup["normalize"](before) == lookup["normalize"](old)

    chosen.setdefault(ROLE, []).append(receipt)
    current = calculate(base, chosen)
    current["vllm_reference_version"] = old["vllm_reference_version"]
    history = old["qualified_replacements"]
    added, = (entry for entry in current["qualified_replacements"] if entry not in history)
    assert (added["engine"], added["input_tokens"], added["selected_receipt_file"]) == (ROLE, LENGTH, receipt.name)
    current["qualified_replacements"] = history + [added]
    for former, revised in zip(old["profiles"], current["profiles"], strict=True):
        if former["input_tokens"] != LENGTH:
            assert former == revised
        else:
            assert {name: value for name, value in former["measured"].items() if name != ROLE} == {
                name: value for name, value in revised["measured"].items() if name != ROLE}
    for role, existing in old["provenance"].items():
        current["provenance"][role] = existing + ([{"file": receipt.name, "sha256": route["normalized_receipt_sha256"]}]
                                                  if role == ROLE else [])
    return current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix", "receipt", "binding", "calculator", "inventory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("source_roots", type=Path, nargs="+")
    print(json.dumps(admit(**vars(parser.parse_args())), indent=2, allow_nan=False))
