"""Apply the validated cold-64K native SWA replay tail result to the throughput-selected matrix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path


PROFILE = 65536
ROLE = "fused_sglang"
QUALITY = "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057"


def admit(matrix, candidate, calculator, inventory, source_roots):
    old = json.loads(matrix.read_bytes())
    receipt = json.loads(candidate.read_bytes())
    assert receipt["engine"] == "sglang"
    assert {(p["input_tokens"], p["phase"]) for p in receipt["phases"]} == {
        (PROFILE, "warmup"), (PROFILE, "formal")
    }
    quality, = receipt["fixed_answer_quality"]
    assert quality["receipt_sha256"] == QUALITY and quality["input_tokens"] == PROFILE
    lookup = run_path(str(inventory))
    base, chosen = lookup["sources"](old, source_roots)
    calculate = run_path(str(calculator))["summarize"]
    before = calculate(base, chosen)
    before["vllm_reference_version"] = old["vllm_reference_version"]
    normalize = lookup["normalize"]
    if normalize(before) != normalize(old):
        raise ValueError("The existing selected matrix does not reproduce from its receipt inventory")

    chosen.setdefault(ROLE, []).append(candidate)
    current = calculate(base, chosen)
    current["vllm_reference_version"] = old["vllm_reference_version"]
    histories = old["qualified_replacements"]
    new, = (item for item in current["qualified_replacements"] if item not in histories)
    assert (new["engine"], new["input_tokens"], new["selected_receipt_file"]) == (ROLE, PROFILE, candidate.name)
    current["qualified_replacements"] = histories + [new]
    for a, b in zip(old["profiles"], current["profiles"], strict=True):
        if a["input_tokens"] != PROFILE:
            assert a == b
        else:
            for role in a["measured"]:
                if role != ROLE:
                    assert a["measured"][role] == b["measured"][role]
            assert a["minimum_fusion_target_tps"] == b["minimum_fusion_target_tps"]
    for role, records in old["provenance"].items():
        if role != ROLE:
            current["provenance"][role] = records
        else:
            added, = (r for r in current["provenance"][ROLE] if r["file"] == candidate.name)
            assert added["sha256"] == sha256(candidate.read_bytes()).hexdigest()
            current["provenance"][ROLE] = records + [added]
    return current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix", "candidate", "calculator", "inventory"):
        parser.add_argument(name, type=Path)
    parser.add_argument("source_roots", type=Path, nargs="+")
    print(json.dumps(admit(**vars(parser.parse_args())), indent=2))
