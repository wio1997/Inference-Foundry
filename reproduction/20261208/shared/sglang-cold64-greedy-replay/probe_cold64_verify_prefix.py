"""Compare cold one-stream greedy outputs and native DSpark progress."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener

from probe_cold64_greedy_replay import observe, post, serialized_prompt


ORIGIN = "http://127.0.0.1:18167"
OUTPUT = 128
PROFILE = 65536


def progress(opener, prompt, key, dp, occurrence, output_tokens=OUTPUT):
    assert post(opener, f"{ORIGIN}/flush_cache?timeout=15", {}, 30).startswith(b"Cache flushed.")
    rid = f"task18-verify-prefix-{key[:12]}-dp{dp}-r{occurrence}"
    payload = {
        "text": prompt, "rid": rid, "routed_dp_rank": dp, "stream": True,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": output_tokens, "ignore_eos": True},
    }
    req = Request(ORIGIN + "/generate", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    tokens, frames, terminal = [], [], None
    start = monotonic()
    with opener.open(req, timeout=180) as response:
        assert response.status == 200
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            item = json.loads(payload)
            meta = item["meta_info"]
            assert (meta["prompt_tokens"], meta["cached_tokens"], meta["id"]) == (PROFILE, 0, rid)
            count = meta["completion_tokens"]
            ids = item["output_ids"]
            assert all(type(token) is int for token in ids) and count >= len(tokens)
            if len(ids) == count:
                assert ids[:len(tokens)] == tokens
                tokens = ids
            else:
                assert len(ids) == count - len(tokens)
                tokens.extend(ids)
            if "spec_verify_ct" in meta:
                frames.append({"committed": count, "verify_rounds": meta["spec_verify_ct"],
                               "accepted_drafts": meta.get("spec_num_correct_drafts"),
                               "proposed_drafts": meta.get("spec_num_proposed_drafts")})
            if meta.get("finish_reason") is not None:
                terminal = meta
    assert terminal is not None and terminal["dp_rank"] == dp
    assert len(tokens) == terminal["completion_tokens"] == output_tokens
    verify = terminal["spec_verify_ct"]
    offered, accepted = (terminal[k] for k in ("spec_num_proposed_drafts", "spec_num_correct_drafts"))
    assert verify > 0 and 0 < offered <= 4 * verify and 0 <= accepted <= offered
    assert all(a["verify_rounds"] <= b["verify_rounds"] for a, b in zip(frames, frames[1:]))
    return {"request_id": rid, "input_sha256": key, "dp": dp, "occurrence": occurrence, "generated_token_ids": tokens,
            "verify_rounds": verify, "proposed_drafts": offered, "accepted_drafts": accepted,
            "acceptance_histogram": terminal.get("spec_correct_drafts_histogram"),
            "elapsed_s": monotonic() - start, "verify_progress_frames": frames}


def run(fixtures, output):
    prompt = json.loads(fixtures.read_bytes())["prompts"][0]
    text, key = prompt["text"], prompt["input_sha256"]
    assert sha256(serialized_prompt(text)).hexdigest() == key and not output.exists()
    opener = build_opener(ProxyHandler({}))
    counts = Counter()
    for dp in (0, 2, 2, 0):
        counts[dp] += 1
        repeat = counts[dp]
        first = observe(opener, ORIGIN, text, key, dp, 1, repeat)
        receipt = progress(opener, text, key, dp, repeat)
        receipt["standalone_first_token"] = first["first_token_top_logprobs"]
        with output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(receipt) + "\n")
    return {"input_sha256": key, "output_tokens": OUTPUT, "requests": sum(counts.values()),
            "samples_sha256": sha256(output.read_bytes()).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixtures", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.fixtures, a.output), indent=2))
