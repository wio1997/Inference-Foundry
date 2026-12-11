"""Score the mixed 4096 scheduler and count its actual local prefill shapes."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from runpy import run_path
import shlex

from stage_cold64_layer_replay import normalized_launch


BATCH = re.compile(rb"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) [^\n]*?\] Prefill batch, ([^\n]+)")


def occurrences(stage, acceptance):
    entry, = (p for p in json.loads(acceptance.read_bytes())["phase_checks"]
              if p["phase"] == "formal" and p["input_tokens"] == 65536)
    window = entry["SQLite_timestamp_contract"]
    first, last = window["SQLite_first_request_wall"], window["SQLite_last_request_wall"]
    raw = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    all_batches = defaultdict(Counter)
    active_batches = defaultdict(Counter)
    for match in BATCH.finditer(raw):
        wall = datetime.strptime(match[1].decode(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        if first <= wall and wall + 1 <= last:
            n = re.search(rb"#new-token: (\d+)", match[3])
            running = re.search(rb"#running-req: (\d+)", match[3])
            if n and running:
                dp, tokens = int(match[2]), int(n[1])
                all_batches[dp][tokens] += 1
                if int(running[1]):
                    active_batches[dp][tokens] += 1
    return {
        "server_log_sha256": sha256(raw).hexdigest(),
        "prefill_rows_all": {dp: dict(sorted(batches.items())) for dp, batches in sorted(all_batches.items())},
        "prefill_rows_with_local_running_requests": {
            dp: dict(sorted(batches.items())) for dp, batches in sorted(active_batches.items())
        },
    }


def audit(job, selected, tools):
    candidate = Path((job / "candidate.path").read_text().strip())
    proof = json.loads((job / "launch-contrast.json").read_bytes())
    assert proof["mixed_prefill_chunk_size"] == 4096 and proof["prefill_only_chunk_size"] == 8192
    assert sha256((candidate / proof["scheduler_relative_path"]).read_bytes()).hexdigest() == proof["scheduler_sha256"]
    for stage in (selected, candidate):
        assert (stage / "formal.exit").read_text().strip() == "0"
    left, right = (normalized_launch(shlex.split((p / "launch.sh").read_text()), p) for p in (selected,candidate))
    assert left == right
    audit_tools = run_path(str(tools / "audit_cold64_prefill_overlap_pair.py"))
    reader = run_path(str(tools / "audit_cann93_cold32_stream_tail.py"))["formal"]
    timeline = run_path(str(tools / "analyze_stream_timeline.py"))["load_times"]
    phases = run_path(str(tools / "compare_vllm_image_stream_phases.py"))["phases"]
    score = run_path(str(tools / "compare_cold64_scheduler_shm.py"))["compare"]
    return {
        "against_selected":score(job,selected,audit_tools,reader,timeline,phases,proof["control_accepted_sha256"]),
        "actual_control_batches":occurrences(selected,audit_tools["accepted"](selected)),
        "actual_candidate_batches":occurrences(candidate,audit_tools["accepted"](candidate)),
    }


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("job","selected","tools"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.job,args.selected,args.tools),indent=2,allow_nan=False))
