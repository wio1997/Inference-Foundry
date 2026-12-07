#!/usr/bin/env bash
set -euo pipefail
umask 077

run=$(realpath -- "$1")
tools=$(realpath -- "$2")
pid=$3
stage=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$stage"

finish() {
    local rc=$?
    printf '%s\n' "$rc" >audit.exit.next
    mv -- audit.exit.next audit.exit
}
trap finish EXIT
trap 'exit 143' TERM
[[ "$pid" =~ ^[0-9]+$ ]]
read -r engine _ <"$run/build.sha256"
[[ "$engine" == 9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc ]]
start_ticks=$(awk '{print $22}' "/proc/$pid/stat")
[[ "$start_ticks" =~ ^[0-9]+$ ]]
deadline=$((SECONDS + 21000))

for length in 65536 131072 262144; do
    validated="$run/aisbench/formal_${length}_validated.json"
    while [[ ! -s "$validated" ]] || ! python3 -m json.tool "$validated" >/dev/null 2>&1; do
        (( SECONDS < deadline )) || exit 75
        live_ticks=$(awk '$3 != "Z" && $3 != "X" {print $22}' "/proc/$pid/stat" 2>/dev/null || true)
        [[ "$live_ticks" == "$start_ticks" ]] || exit 76
        sleep 40
    done
    output="$stage/formal-${length}"
    mkdir -- "$output"
    ionice -c 3 nice -n 15 python3 export_xllm_formal_timeline.py "$run" "$length" \
        --reference-tools "$tools" >"$output/client.json.next"
    mv -- "$output/client.json.next" "$output/client.json"
    ionice -c 3 nice -n 15 python3 analyze_xllm_completion_window.py \
        "$run/rank-0.log" "$validated" "$output/client.json" \
        --server-timezone Asia/Shanghai --stream-reader "$tools/analyze_stream_timeline.py" >"$output/server.json.next"
    mv -- "$output/server.json.next" "$output/server.json"
    python3 - "$run/aisbench/ownership.jsonl" "$validated" "$output" "$length" <<'PY'
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

path, validated, out = (Path(item) for item in sys.argv[1:4])
length = int(sys.argv[4])
prefix = f"formal_{length}_"
snapshots = Counter()
for line in path.read_text().splitlines():
    row = json.loads(line)
    if row["phase"].startswith(prefix):
        snapshots[(row["phase"], row["task_pids"], row["foreign_processes"])] += 1
assert snapshots, "No ownership samples for formal phase"
assert all(foreign == 0 and task == 16 for (_, task, foreign) in snapshots), "Unexpected formal ownership"
assert any(phase == prefix+"during" for phase, _, _ in snapshots), "Missing concurrent ownership sample"
benchmark = json.loads(validated.read_text())
client = json.loads((out / "client.json").read_text())["phase"]
server = json.loads((out / "server.json").read_text())
assert client["valid_requests"] == server["server"]["requests"] == 32
result = {
    "input_tokens": length,
    "output_tokens_per_request": client["output_tokens_per_request"],
    "client_verified_tps": client["output_tokens_per_s"],
    "server_mean_ttft_ms": server["server"]["ttft_mean_ms"],
    "server_mean_tpot_ms": server["server"]["tpot_mean_ms"],
    "input_details_sha256": benchmark["request"]["details_sha256"],
    "validation_sha256": sha256(validated.read_bytes()).hexdigest(),
    "phase_ownership_snapshots": sum(snapshots.values()),
    "phase_ownership_samples": [{"phase": p, "task_pids": a, "foreign_processes": b, "count": n}
                                for (p,a,b),n in sorted(snapshots.items())],
}
temp = out / "verified.json.next"
temp.write_text(json.dumps(result, indent=2) + "\n")
temp.replace(out / "verified.json")
PY
done
