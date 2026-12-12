"""Derive fixed-prefix input IDs from the qualified per-request DSpark trace."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

from audit_cold32_dspark_cohorts import request_bindings


PROMPT_TOKENS = 32768
OUTPUT_TOKENS = 1024


def actual_tokens(records):
    """Reconstruct committed drafts plus the target token at each verify."""
    token_ids = []
    steps = sorted(records, key=lambda row: row["prefix_len"])
    for row in steps:
        assert row["prefix_len"] == PROMPT_TOKENS + len(token_ids)
        count = row["acc_len"]
        assert 1 <= count <= 1 + len(row["draft_tokens"])
        token_ids.extend(row["draft_tokens"][:count - 1])
        token_ids.append(row["bonus_token"])
    return token_ids, steps


def match_rendering(tokenizer, native, prediction):
    """Accept a completion only if its scored-length IDs render the client text."""
    candidates = [(native, 0)]
    # The first scored token can predate the native verify ledger. Require
    # the rest of the scored tokenization to match before recovering it.
    scored = tokenizer.encode(prediction, add_special_tokens=False)
    if len(scored) == OUTPUT_TOKENS and native[:OUTPUT_TOKENS - 1] == scored[1:]:
        candidates.append((scored, 1))
    accepted = []
    for ids, shift in candidates:
        if len(ids) < OUTPUT_TOKENS:
            continue
        ids = ids[:OUTPUT_TOKENS]
        if tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) == prediction:
            accepted.append((ids, shift))
    return accepted[0] if len(accepted) == 1 else None


def actual_prompt_ids(tokenizer, text):
    choices = {tuple(tokenizer.encode(text, add_special_tokens=add_special)) for add_special in (False, True)}
    ids, = (seq for seq in choices if len(seq) == PROMPT_TOKENS)
    return list(ids)


def server_records(raw_state, wanted):
    groups = defaultdict(list)
    states = json.loads(raw_state)["internal_states"]
    assert len(states) == 4
    for state in states:
        payload = state["dspark_info_record"]
        assert (payload["simulate_acc_len"] or 0) <= 0
        for row in payload["records"]:
            for req in row.get("reqs") or ():
                rid = req.get("rid")
                if rid:
                    key = sha256(rid.encode()).hexdigest()
                    if key in wanted:
                        groups[key].append(req)
    assert groups.keys() == wanted
    return groups


def prepare(stage, audit_file, tokenizer, output):
    raw_audit = audit_file.read_bytes()
    audit = json.loads(raw_audit)
    assert audit["matched_requests"] == 32
    receipt, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    accepted = receipt.read_bytes()
    assert sha256(accepted).hexdigest() == audit["accepted_phases_sha256"]
    phase, = (p for p in json.loads(accepted)["phase_checks"] if p["phase"] == "formal")
    details_path = receipt.parent / phase["details"]
    details_raw = details_path.read_bytes()
    assert sha256(details_raw).hexdigest() == phase["details_sha256"]
    details = {sha256(json.dumps(row["input"], sort_keys=True, ensure_ascii=False).encode()).hexdigest(): row
               for row in map(json.loads, details_raw.splitlines())}
    assert len(details) == 32 and all(isinstance(r["input"], str) and isinstance(r["prediction"], str)
                                      and r["output_tokens"] == OUTPUT_TOKENS for r in details.values())
    clock = phase["SQLite_timestamp_contract"]
    marker_log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    bindings = request_bindings(marker_log, set(details), clock["SQLite_first_request_wall"], clock["SQLite_last_request_wall"])
    state = (stage / "dspark-state.raw.json").read_bytes()
    verify = server_records(state, set(bindings.values()))
    matched = {}
    skipped = []
    for tag, row in details.items():
        native, steps = actual_tokens(verify[bindings[tag]])
        match = match_rendering(tokenizer, native, row["prediction"])
        if match is None:
            skipped.append(tag)
            continue
        completion, shift = match
        matched[tag] = (completion, steps, shift)

    ranked = [row["input_sha256"] for row in audit["requests"]]
    slow = [tag for tag in ranked[:8] if tag in matched]
    other = [tag for tag in ranked[8:] if tag in matched]
    if not slow or not other:
        raise ValueError(f"Completion proof lacks both cohorts ({len(slow)} of 8 and {len(other)} of 24 verified)")
    probes = []
    public = []
    for cohort, keys in (("highest_tpot", slow), ("other", other[::3][:8])):
        for tag in keys:
            completion, steps, shift = matched[tag]
            next_step = min(steps, key=lambda row: (abs(row["prefix_len"] - PROMPT_TOKENS + shift - 512), row["prefix_len"]))
            offset = next_step["prefix_len"] - PROMPT_TOKENS + shift
            assert 496 <= offset <= 528
            ids = actual_prompt_ids(tokenizer, details[tag]["input"]) + completion[:offset]
            pair_id = f"c32-fixed-{cohort}-{len(probes):02d}"
            prompt_digest = sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            proof = {"probe_id": pair_id, "cohort": cohort, "input_sha256": tag, "prefix_ids_sha256": prompt_digest,
                     "generated_prefix_tokens": offset, "pre_verify_tokens_recovered": shift,
                     "same_step_original_committed_tokens": next_step["acc_len"]}
            public.append(proof)
            probes.append({**proof, "input_ids": ids, "expected_next_ids": completion[offset:offset + 16]})

    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as private_file:
        json.dump({"probes": probes}, private_file, separators=(",", ":"))
        private_file.write("\n")
    return {"scope": "Fixed-prefix diagnostic inputs only. Native committed output tokens must render identically to the accepted client output before use. Private token IDs are retained on the task host.",
            "source_audit_sha256": sha256(raw_audit).hexdigest(), "native_state_sha256": sha256(state).hexdigest(),
            "skipped_rendering_mismatches": len(skipped), "matched_output_renderings": len(matched), "probes": public}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "audit_file", "model", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    # The local-directory branch of the benchmark's get_tokenizer uses the
    # same Hugging Face loader. Import it directly in the CPU-only container.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
    print(json.dumps(prepare(args.stage, args.audit_file, tokenizer, args.output), indent=2, allow_nan=False))
