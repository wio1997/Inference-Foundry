"""Replay the exact same fixed prefix IDs and audit the first native verify."""

import argparse
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


BASE = "http://127.0.0.1:18167"
FOLD = re.compile(
    rb"TASK18_FIXED_PREFIX_FOLD dp=(\d+) step=(\d+) folded=([01]) target_folded=([01]) target_graph=([01]) rids=([a-z0-9_,-]+)"
)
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


def analyze(batch, server, log, binding_file):
    recorders = [state["dspark_info_record"] for state in server["internal_states"]]
    assert len(recorders) == 4 and all((r["simulate_acc_len"] or 0) <= 0 for r in recorders)
    fold_records = defaultdict(set)
    for dp, step, folded, target_folded, target_graph, rids in FOLD.findall(log):
        modes = tuple(value == b"1" for value in (folded, target_folded, target_graph))
        for rid in rids.decode().split(","):
            fold_records[rid, int(step)].add((int(dp), modes))
    observed = defaultdict(list)
    for recorder in recorders:
        for row in recorder["records"]:
            for req in row.get("reqs") or ():
                rid = req.get("rid")
                if rid in batch:
                    observed[rid].append((req, row["forward_ct"]))
    first = {rid: min(observed[rid], key=lambda row: (row[0]["prefix_len"], row[1]))
             for rid in batch if observed[rid]}
    binding = []
    for rid, (probe, response) in batch.items():
        item = {"probe_id": probe["probe_id"], "client_prompt_tokens": response["meta_info"]["prompt_tokens"],
                "cache_hits": response["meta_info"]["cached_tokens"], "native_records": len(observed[rid])}
        if rid in first:
            request, step = first[rid]
            modes = sorted(fold_records[rid, step])
            item.update(native_first_prefix=request["prefix_len"], first_step=step, matching_modes=modes)
        binding.append(item)
    binding_file.write_text(json.dumps({"requests": binding}, indent=2) + "\n")
    assert first.keys() == batch.keys()
    result = []
    for rid, (probe, response) in batch.items():
        meta = response["meta_info"]
        actual = response["output_ids"]
        expected_prefix_len = len(probe["input_ids"])
        assert meta["prompt_tokens"] == expected_prefix_len
        assert meta["cached_tokens"] == 0, "The sampled request reused a prefix warmed by the preceding batch"
        assert meta["completion_tokens"] == len(actual) == NEW_TOKENS
        request, step = first[rid]
        assert request["prefix_len"] == expected_prefix_len, f"Unexpected native first prefix for {probe['probe_id']}"
        recorded_modes = fold_records[rid, step]
        assert len(recorded_modes) == 1, f"Missing or ambiguous route for {probe['probe_id']}"
        _, (proposal_folded, target_folded, target_graph) = next(iter(recorded_modes))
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
    summary = analyze(batch, state, args.server_log.read_bytes(), Path("probe-binding.json"))
    print(json.dumps({"scope": "Fixed-prefix diagnosis. Both arms warm up and flush the radix cache before measured generation.",
                      "private_prefixes_sha256": sha256(payload).hexdigest(), "probes": summary}, indent=2))
