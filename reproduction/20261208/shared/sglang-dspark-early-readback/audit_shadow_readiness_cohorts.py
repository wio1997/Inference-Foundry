"""Group early and native copy readiness observations by native Decode step."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


PATTERN = re.compile(
    rb"TASK18_SHADOW_READINESS tp=(\d+) prior=(\d+) early=([01]) native=([01]) epoch_ns=(\d+)"
)
RANKS = set(range(16))


def summarize(log, first, last):
    groups = defaultdict(dict)
    for tp, step, early, native, timestamp in PATTERN.findall(log):
        rank, previous_step, epoch_ns = int(tp), int(step), int(timestamp)
        if not first <= epoch_ns <= last:
            continue
        if rank not in RANKS or rank in groups[previous_step]:
            raise ValueError(f"Invalid or duplicate readiness observation for {rank=} and {previous_step=}")
        groups[previous_step][rank] = (int(early), int(native), epoch_ns)
    if not groups:
        raise ValueError("No qualified readiness observations")

    samples = Counter()
    by_rank = defaultdict(Counter)
    complete = 0
    any_rank_leads = all_ranks_lead = all_ranks_early_ready = all_ranks_native_ready = 0
    complete_dp = Counter()
    dp_lead = Counter()
    spreads = []
    for rows in groups.values():
        for rank, (early, native, _) in rows.items():
            state = f"early_{early}_native_{native}"
            samples[state] += 1
            by_rank[rank][state] += 1
        for dp in range(4):
            cohort = set(range(4 * dp, 4 * dp + 4))
            if cohort <= rows.keys():
                complete_dp[dp] += 1
                dp_lead[dp] += all(rows[rank][:2] == (1, 0) for rank in cohort)
        if rows.keys() != RANKS:
            continue
        complete += 1
        stamps = [sample[2] for sample in rows.values()]
        spreads.append((max(stamps) - min(stamps)) / 1e6)
        lead_count = sum(sample[:2] == (1, 0) for sample in rows.values())
        any_rank_leads += lead_count > 0
        all_ranks_lead += lead_count == 16
        all_ranks_early_ready += all(early for early, _, _ in rows.values())
        all_ranks_native_ready += all(native for _, native, _ in rows.values())

    return {
        "rank_observations": dict(samples),
        "rank_observations_by_tp": {rank: dict(counts) for rank, counts in sorted(by_rank.items())},
        "native_decode_steps_observed": len(groups),
        "native_decode_steps_with_all_16_ranks": complete,
        "complete_steps_with_any_early_only_rank": any_rank_leads,
        "complete_steps_with_all_ranks_early_only": all_ranks_lead,
        "complete_steps_with_all_early_ready": all_ranks_early_ready,
        "complete_steps_with_all_native_ready": all_ranks_native_ready,
        "steps_with_complete_four_rank_dp_group": dict(complete_dp),
        "steps_with_four_early_only_ranks_by_dp_group": dict(dp_lead),
        "complete_step_host_epoch_spread_ms_max": max(spreads, default=None),
    }


def audit(job):
    assert (job / "audit.exit").read_text().strip() == "0"
    audit_raw = (job / "early-readback-audit.json").read_bytes()
    readback = json.loads(audit_raw)
    assert readback["mode"] == "shadow"
    stage = Path((job / "candidate.path").read_text().strip())
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    receipt = accepted.read_bytes()
    assert sha256(receipt).hexdigest() == readback["accepted_phases_sha256"]
    formal, = (v for v in json.loads(receipt)["phase_checks"] if v["phase"] == "formal")
    clock = formal["SQLite_timestamp_contract"]
    assert clock["SQLite_contained_by_CLI_wall"]
    first, last = (round(clock[key] * 1e9) for key in ("SQLite_first_request_wall", "SQLite_last_request_wall"))
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    assert sha256(log).hexdigest() == readback["server_log_sha256"]
    result = summarize(log, first, last)
    assert result["rank_observations"] == readback["readiness_before_extend"]
    return {"scope": "Same host and native steps. Each early query precedes its native query. Readiness counts do not establish safe or faster result retirement.",
            "shadow_audit_sha256": sha256(audit_raw).hexdigest(), **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(audit(parser.parse_args().job), indent=2, allow_nan=False))
