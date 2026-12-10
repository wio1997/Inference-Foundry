"""Run three serialized copies of one already qualified cold prompt."""

import argparse
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from probe_cold64_greedy_replay import observe, serialized_prompt


def run(fixtures, raw_results, expected_hc_sha256=None, verify_deterministic_collectives=False,
        verify_aicpu_row_group=False):
    resolved = {}
    if verify_deterministic_collectives:
        if os.environ.get("HCCL_DETERMINISTIC") != "true":
            raise ValueError("The container must receive the deterministic HCCL setting")
        resolved["HCCL_DETERMINISTIC"] = "true"
    if verify_aicpu_row_group:
        if os.environ.get("HCCL_OP_EXPANSION_MODE") != "AIV" or os.environ.get("HCCL_DETERMINISTIC"):
            raise ValueError("AI_CPU row-group contrast requires the original process HCCL settings")
        resolved["HCCL_OP_EXPANSION_MODE"] = "AIV"
        resolved["HCCL_DETERMINISTIC"] = None
    if expected_hc_sha256:
        spec = find_spec("hc_row_shard")
        if spec is None or not spec.origin:
            raise ValueError("The runtime cannot resolve the instrumented HC row module")
        digest = sha256(Path(spec.origin).read_bytes()).hexdigest()
        if digest != expected_hc_sha256:
            raise ValueError("The resolved HC row module does not match the staged source")
        resolved["resolved_hc_sha256"] = digest
    fixture = json.loads(fixtures.read_bytes())
    prompt = fixture["prompts"][0]
    key = prompt["input_sha256"]
    assert sha256(serialized_prompt(prompt["text"])).hexdigest() == key
    assert not raw_results.exists()
    arm = fixtures.parent / "layer-probe-arm.json"
    next_arm = arm.with_suffix(".tmp")
    assert not arm.exists()
    opener = build_opener(ProxyHandler({}))
    try:
        for occurrence in range(1, 4):
            tag = {"input_sha256": key, "target_dp": 0, "occurrence": occurrence}
            next_arm.write_text(json.dumps(tag) + "\n")
            next_arm.replace(arm)
            sample = observe(opener, "http://127.0.0.1:18167", prompt["text"],
                             key, 0, 1, occurrence, target_only=True)
            with raw_results.open("a", encoding="utf-8") as out:
                out.write(json.dumps(sample) + "\n")
    finally:
        arm.unlink(missing_ok=True)
    return {"scope": "Three one-token cold requests outside formal scoring, same prompt and DP, target only.",
            "input_sha256": key, "requests": 3, "samples_sha256": sha256(raw_results.read_bytes()).hexdigest(),
            **resolved}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixtures", type=Path)
    p.add_argument("raw_results", type=Path)
    p.add_argument("--target-only", action="store_true", required=True)
    p.add_argument("--expected-hc-sha256")
    p.add_argument("--verify-deterministic-collectives", action="store_true")
    p.add_argument("--verify-aicpu-row-group", action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args.fixtures, args.raw_results, args.expected_hc_sha256,
                         args.verify_deterministic_collectives, args.verify_aicpu_row_group), indent=2))
