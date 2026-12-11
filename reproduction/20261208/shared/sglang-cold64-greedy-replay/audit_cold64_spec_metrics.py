"""Reconcile C16 diagnostic request counters with frozen input and SQLite clocks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median

from stage_cold64_spec_metrics import COUNTERS


def audit(accepted, tools):
    raw = accepted.read_bytes()
    phases = json.loads(raw)["phase_checks"]
    phase, = (p for p in phases if p["input_tokens"] == 65536 and p["phase"] == "formal")
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    timeline = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    times, digest = reader(accepted, timeline, 65536)
    details = (accepted.parent / phase["details"]).read_bytes()
    assert sha256(details).hexdigest() == phase["details_sha256"]
    records = []
    for line in details.splitlines():
        row = json.loads(line)
        key = sha256(json.dumps(row["input"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        counts = row["extra_details_data"]["sglang_spec_tokens"]
        assert all(type(counts[k]) is int and counts[k] >= 0 for k in COUNTERS)
        rounds = counts["spec_verify_ct"]
        proposed = counts["spec_num_proposed_drafts"]
        accepted_tokens = counts["spec_num_correct_drafts"]
        assert rounds > 0 and proposed == 4 * rounds and accepted_tokens <= proposed
        frames = times[key]
        records.append((frames[0], {
            "input_sha256":key, "verify_rounds":rounds, "proposed_drafts":proposed,
            "accepted_drafts":accepted_tokens, "ttft_s":frames[1]-frames[0],
            "post_first_s":frames[-1]-frames[1],
        }))
    records.sort(key=lambda l:l[0])
    assert len(records) == len({v["input_sha256"] for _,v in records}) == 32
    records = [r for _,r in records]
    return {
        "scope":"Native SGLang speculative counters with opt-in final SSE extension, outside formal scoring",
        "proposed_drafts_semantics":"Nominal proposal capacity reported by SGLang, four times Verify rounds",
        "accepted_phases_sha256":digest,
        "details_sha256":phase["details_sha256"],
        "requests":records,
        "initial_wave_median_verify_rounds":median(r["verify_rounds"] for r in records[:16]),
        "refill_wave_median_verify_rounds":median(r["verify_rounds"] for r in records[16:]),
    }


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accepted",type=Path)
    parser.add_argument("tools",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.accepted,args.tools),indent=2,allow_nan=False))
