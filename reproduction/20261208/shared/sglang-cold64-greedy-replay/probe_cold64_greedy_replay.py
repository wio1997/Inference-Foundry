"""Compare cold greedy token IDs with one request on a pinned DP group."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener


PREFIX_LENGTH = 32
PROFILE = 65536
DP_SEQUENCE = (0, 2, 2, 0)


def serialized_prompt(prompt):
    return json.dumps(prompt, ensure_ascii=False, sort_keys=True).encode()


def post(opener, url, payload, timeout):
    data = json.dumps(payload).encode()
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with opener.open(req, timeout=timeout) as response:
        assert response.status == 200
        return response.read()


def first_logprobs(meta):
    top = meta.get("output_top_logprobs") or []
    if not top or not top[0]:
        return []
    return [{"id": row[1], "logprob": row[0]} for row in top[0]]


def observe(opener, origin, prompt, input_sha, dp, count, repeat, *, target_only=False):
    flushed = post(opener, f"{origin}/flush_cache?timeout=15", {}, 30)
    assert flushed.startswith(b"Cache flushed.")
    rid = f"cold64-greedy-{input_sha[:12]}-dp{dp}-n{count}-r{repeat}"
    now = monotonic()
    body = post(opener, origin + "/generate", {
        "text": prompt,
        "rid": rid,
        "routed_dp_rank": dp,
        "stream": False,
        "return_logprob": count == 1,
        "top_logprobs_num": 2 if count == 1 else 0,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": count, "ignore_eos": True},
    }, 180)
    elapsed = monotonic() - now
    info = json.loads(body)
    tokens, meta = info["output_ids"], info["meta_info"]
    assert len(tokens) == meta["completion_tokens"] == count and meta["prompt_tokens"] == PROFILE
    assert meta["cached_tokens"] == 0 and meta["dp_rank"] == dp and meta["id"] == rid
    assert all(type(token) is int for token in tokens)
    verify = meta.get("spec_verify_ct", 0)
    assert (verify == 0 if count == 1 or target_only else verify > 0)
    return {
        "input_sha256": input_sha,
        "dp": dp,
        "maximum_output_tokens": count,
        "repeat": repeat,
        "token_ids": tokens,
        "first_token_top_logprobs": first_logprobs(meta),
        "verify_rounds": verify,
        "accepted_drafts": meta.get("spec_num_correct_drafts", 0),
        "proposed_drafts": meta.get("spec_num_proposed_drafts", 0),
        "client_wall_s": elapsed,
    }


def compare(samples):
    rows = defaultdict(dict)
    for row in samples:
        rows[row["input_sha256"]][row["dp"], row["maximum_output_tokens"], row["repeat"]] = row["token_ids"]
    result = {}
    for key, tokens in rows.items():
        cases = []
        for count in (1, PREFIX_LENGTH):
            for dp in (0, 2):
                a, b = (tokens[dp, count, repeat] for repeat in (1, 2))
                prefix = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), count)
                cases.append({"dp": dp, "maximum_output_tokens": count, "common_prefix_tokens": prefix})
        result[key] = {
            "same_dp_repeated_pairs": cases,
            "first_ids_by_dp_and_length": {
                f"dp{dp}_length{count}": [tokens[dp, count, repeat][0] for repeat in (1, 2)]
                for dp in (0, 2) for count in (1, PREFIX_LENGTH)
            },
        }
    return result


def run(fixtures, origin, output, *, target_only=False):
    source = json.loads(fixtures.read_bytes())
    assert len(source["prompts"]) == 2
    opener = build_opener(ProxyHandler({}))
    samples = []
    for prompt in source["prompts"]:
        text, expected = prompt["text"], prompt["input_sha256"]
        assert sha256(serialized_prompt(text)).hexdigest() == expected
        for count in (1, PREFIX_LENGTH):
            repeats = defaultdict(int)
            for dp in DP_SEQUENCE:
                repeats[dp] += 1
                observed = observe(opener, origin, text, expected, dp, count, repeats[dp], target_only=target_only)
                with output.open("a", encoding="utf-8") as raw:
                    raw.write(json.dumps(observed) + "\n")
                samples.append(observed)
    return {
        "scope": "Sequential cold requests with native API and direct DP routing. Logprobs are requested "
                 "only for one-token probes. This measures token agreement and is outside formal throughput scoring.",
        "control_accepted_sha256": source["control_accepted_sha256"],
        "target_only": target_only,
        "samples": len(samples),
        "comparison": compare(samples),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("raw_results", type=Path)
    parser.add_argument("--target-only", action="store_true")
    args = parser.parse_args()
    assert not args.raw_results.exists()
    print(json.dumps(run(args.fixtures, "http://127.0.0.1:18167", args.raw_results,
                         target_only=args.target_only), indent=2))
