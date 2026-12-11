"""Read native per-Verify records for the matched worst formal tail input."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from probe_cold64_greedy_replay import serialized_prompt
from probe_cold64_verify_prefix import ORIGIN, progress


OUTPUT = 1024


def native_records(opener, rid):
    with opener.open(ORIGIN + "/server_info", timeout=80) as response:
        state = json.load(response)
    by_forward = {}
    for worker in state["internal_states"]:
        dump = worker.get("dspark_info_record")
        if dump is None:
            continue
        assert {"core", "reqs"} <= set(dump["components"])
        for record in dump["records"]:
            for req in record.get("reqs", ()):
                if req.get("rid") != rid:
                    continue
                row = {key: record[key] for key in ("forward_ct", "bs", "verify_tokens_graph_key")
                       if key in record}
                row.update({key: req[key] for key in ("prefix_len", "verify_len", "acc_len", "correct_drafts",
                                                      "cap_trim", "bonus_token", "draft_tokens")})
                key = row["forward_ct"]
                assert key not in by_forward or by_forward[key] == row
                by_forward[key] = row
    assert by_forward, "No native Verify records matched the direct-route request"
    rows = [by_forward[key] for key in sorted(by_forward)]
    assert all(a["prefix_len"] <= b["prefix_len"] for a, b in zip(rows, rows[1:]))
    return rows


def run(fixtures, output):
    prompt = json.loads(fixtures.read_bytes())["prompts"][0]
    text, key = prompt["text"], prompt["input_sha256"]
    assert sha256(serialized_prompt(text)).hexdigest() == key and not output.exists()
    visible_output = output.with_name("visible-samples.jsonl")
    assert not visible_output.exists()
    opener = build_opener(ProxyHandler({}))
    for repeat in (1, 2):
        measured = progress(opener, text, key, 0, repeat, output_tokens=OUTPUT)
        with visible_output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(measured) + "\n")
        native = native_records(opener, measured["request_id"])
        measured["native_verify"] = native
        measured["native_verify_count_matches_terminal"] = len(native) == measured["verify_rounds"]
        measured["native_verify_minus_terminal_count"] = len(native) - measured["verify_rounds"]
        with output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(measured) + "\n")
    return {"input_sha256": key, "output_tokens": OUTPUT, "requests": 2,
            "samples_sha256": sha256(output.read_bytes()).hexdigest(),
            "visible_samples_sha256": sha256(visible_output.read_bytes()).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixtures", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.fixtures, a.output), indent=2))
