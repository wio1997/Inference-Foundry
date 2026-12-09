"""Check whether the historical cold32K tail follows a changed generation path."""

import argparse
from hashlib import sha256
import json
from os.path import commonprefix
from pathlib import Path
from runpy import run_path

FORMAL = {
    "selected": "642fc3c9fddc9da883a84eaa747707009101105736c13f033742d57b20a7b836",
    "observed_replay": "279305c60cbb943f940916e0ebf343edae69e4955abcbc5efb2c3bf57f31c1da",
}
QUALITY = "3ea9e948ee0ef2e9e90e20c3e7c17b93d4bf0e842922b7285b0e102d2a6b6087"
TAIL = "e5dd710f24f74ff2854bac339db59e38ef1f681d4fb28cc295f3bdd1c150ab03"


def measured(root, kind, reader, clock):
    evidence = root / "aisbench"
    raw = (evidence / "formal_32768_validated.json").read_bytes()
    if sha256(raw).hexdigest() != FORMAL[kind] or sha256((root / "fixed-answer-32768.json").read_bytes()).hexdigest() != QUALITY:
        raise ValueError("The original selected run or its observed replay changed")
    record = json.loads(raw)
    request = record["request"]
    if not (record["steady_activity_passed"] and request["exact_actual_inputs_match_shared_dataset"]) or (
        request["input_tokens"], request["successful"], request["output_tokens"], request["max_concurrency"]
    ) != (32768, 32, 1024, 16):
        raise ValueError("Unexpected cold32K request shape")
    outputs = {}
    streams = reader(evidence, request, clock, outputs)
    if any(not isinstance(text, str) or not text for text in outputs.values()):
        raise ValueError("Incomplete free-generation outputs")
    return streams, outputs


def compare(selected, observed_replay, stream_tools, timeline):
    reader = run_path(str(stream_tools))["read_streams"]
    clock = run_path(str(timeline))["load_times"]
    a, text_a = measured(selected, "selected", reader, clock)
    b, text_b = measured(observed_replay, "observed_replay", reader, clock)
    if a.keys() != b.keys() or TAIL not in a:
        raise ValueError("The historical prompt is not part of the same frozen replay")
    return {
        "scope": "Observed free-generation prediction strings and client timings. Shared characters are not token-level agreement; fixed-answer checks are separate.",
        "formal_sha256": FORMAL,
        "frozen_inputs": len(a),
        "identical_output_count": sum(text_a[k] == text_b[k] for k in a),
        "historical_tail": {
            "input_sha256": TAIL,
            "same_output": text_a[TAIL] == text_b[TAIL],
            "common_prefix_characters": len(commonprefix((text_a[TAIL], text_b[TAIL]))),
            "selected_response_characters": len(text_a[TAIL]),
            "observed_replay_response_characters": len(text_b[TAIL]),
            "selected_post_first_seconds": a[TAIL][-1] - a[TAIL][1],
            "observed_replay_post_first_seconds": b[TAIL][-1] - b[TAIL][1],
            "selected_client_stream_intervals": len(a[TAIL]) - 2,
            "observed_replay_client_stream_intervals": len(b[TAIL]) - 2,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selected", "observed_replay", "stream_tools", "timeline"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))
