"""Replay the exact same fixed prefix IDs and audit the first native verify."""

import argparse
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


BASE = "http://127.0.0.1:18167"
FOLD = re.compile(rb"TASK18_FIXED_PREFIX_FOLD dp=(\d+) step=(\d+) folded=([01]) target_folded=([01]) target_graph=([01])")
NEW_TOKENS = 16


def ids_hash(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def send(opener, route, payload=None):
    request = Request(BASE + route, data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=450) as response:
        return json.load(response)


def flush_warmed_prefixes(opener):
    request = Request(BASE + "/flush_cache?timeout=20", method="POST")
    with opener.open(request, timeout=30) as response:
        assert response.read().startswith(b"Cache flushed.\n")


def run_batch(opener, probes, run):
    rids = [f"{run}-{probe['probe_id']}" for probe in probes]
    responses = send(opener, "/generate", {"rid": rids, "input_ids": [p["input_ids"] for p in probes],
                                         "sampling_params": {"temperature": 0, "max_new_tokens": NEW_TOKENS},
                                         "stream": False, "return_logprob": False})
    assert len(responses) == len(probes)
    outputs = {}
    for response in responses:
        rid = response["meta_info"]["id"]
        assert rid in rids and rid not in outputs
        outputs[rid] = response
    return {rid: (probe, outputs[rid]) for rid, probe in zip(rids, probes)}


def analyze(batch, server, log):
    recorders = [state["dspark_info_record"] for state in server["internal_states"]]
    assert len(recorders) == 4 and all((r["simulate_acc_len"] or 0) <= 0 for r in recorders)
    fold_records = defaultdict(set)
    for dp, step, folded, target_folded, target_graph in FOLD.findall(log):
        modes = tuple(value == b"1" for value in (folded, target_folded, target_graph))
        fold_records[int(dp), int(step)].add(modes)
    observed = defaultdict(list)
    for dp, recorder in enumerate(recorders):
        for row in recorder["records"]:
            for req in row.get("reqs") or ():
                rid = req.get("rid")
                if rid in batch:
                    observed[rid].append((req, fold_records[dp, row["forward_ct"]]))
    assert observed.keys() == batch.keys()
    result = []
    for rid, (probe, response) in batch.items():
        meta = response["meta_info"]
        actual = response["output_ids"]
        expected_prefix_len = len(probe["input_ids"])
        assert meta["prompt_tokens"] == expected_prefix_len
        assert meta["cached_tokens"] == 0, "The sampled request reused a prefix warmed by the preceding batch"
        assert meta["completion_tokens"] == len(actual) == NEW_TOKENS
        request, folded = min(observed[rid], key=lambda row: row[0]["prefix_len"])
        assert request["prefix_len"] == expected_prefix_len and len(folded) == 1
        proposal_folded, target_folded, target_graph = next(iter(folded))
        result.append({"probe_id": probe["probe_id"], "cohort": probe["cohort"],
                       "input_ids_sha256": ids_hash(probe["input_ids"]), "output_ids_sha256": ids_hash(actual),
                       "cached_tokens": meta["cached_tokens"],
                       "output_matches_original_continuation": actual == probe["expected_next_ids"],
                       "first_proposal_folded": proposal_folded, "first_target_folded": target_folded,
                       "first_target_graph": target_graph,
                       "first_draft_ids_sha256": ids_hash(request["draft_tokens"]),
                       "first_committed_tokens": request["acc_len"], "first_correct_drafts": request["correct_drafts"]})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_prefixes", type=Path)
    parser.add_argument("server_log", type=Path)
    args = parser.parse_args()
    payload = args.private_prefixes.read_bytes()
    probes = json.loads(payload)["probes"]
    assert len(probes) == 15 and len({probe["probe_id"] for probe in probes}) == 15
    for probe in probes:
        assert ids_hash(probe["input_ids"]) == probe["prefix_ids_sha256"]
        assert len(probe["expected_next_ids"]) == NEW_TOKENS
    client = build_opener(ProxyHandler({}))
    run_batch(client, probes, "warmup")
    flush_warmed_prefixes(client)
    batch = run_batch(client, probes, "fixed")
    state = send(client, "/server_info")
    summary = analyze(batch, state, args.server_log.read_bytes())
    print(json.dumps({"scope": "Fixed-prefix diagnosis. Both arms warm up and flush the radix cache before measured generation.",
                      "private_prefixes_sha256": sha256(payload).hexdigest(), "probes": summary}, indent=2))
