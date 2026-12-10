"""Run three serialized copies of one already qualified cold prompt."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from probe_cold64_greedy_replay import observe, serialized_prompt


def run(fixtures, raw_results):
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
            "input_sha256": key, "requests": 3, "samples_sha256": sha256(raw_results.read_bytes()).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixtures", type=Path)
    p.add_argument("raw_results", type=Path)
    p.add_argument("--target-only", action="store_true", required=True)
    args = p.parse_args()
    print(json.dumps(run(args.fixtures, args.raw_results), indent=2))
