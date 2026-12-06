#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
prior=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
[[ "$stage" == "$root/log/sglang-qli-geometry.virtual-service."* ]]
test "$(cat "$stage/peer-preflight.exit")" = 0
[[ "$prior" == */log/deepinfer-stock-quality.recovery.* ]]
verified=$(cat "$stage/verified-launch.path")
[[ "$verified" == "$root/sglang-diagnostic-inputs/two-donor-runtime."*/mixed-trace.* ]]
test -s "$verified/qli-virtual-overlay.json"
runtime=$(dirname -- "$verified")
cd -- "$stage"
exec {guard}>portable-service.lock
flock -n "$guard"

finish() {
    local code=$?
    printf '%s\n' "$code" >portable-service.exit.next
    mv -f -- portable-service.exit.next portable-service.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 30000))
until [[ -s "$prior/quality.exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    read -r previous_pid <"$prior/quality.pid"
    [[ "$previous_pid" =~ ^[0-9]+$ ]] || exit 76
    if ! ps -p "$previous_pid" -o pid= >/dev/null; then
        [[ -s "$prior/quality.exit" ]] || exit 76
        break
    fi
    sleep 60
done

export TASK18_SGLANG_TRACE_ROOT="$root"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_SGLANG_QLI_VIRTUAL_OVERLAY="$stage"
export TASK18_SGLANG_TRACE_DEVICE_WAIT_SECONDS=21600
unset TASK18_SGLANG_TRACE_DRY_RUN TASK18_SGLANG_PREFILL_PROFILE_STEP TASK18_SGLANG_DP_SPEC_PREFILL_COORDINATION
unset TASK18_SGLANG_DP_ENGRAM_OVERLAY TASK18_SGLANG_DP_SPARSE_OVERLAY TASK18_SGLANG_QLI_WORK_OVERLAY
timeout --kill-after=60 25800 bash "$stage/run_sglang_mixed_trace.sh" "$runtime" "$pool" "$root/sglang-diagnostic-inputs/trace-tools" 262144 isolated
out=$(cat "$stage/artifact.path")
[[ "$out" == "$runtime/mixed-trace."* && "$out" != "$verified" ]]
python3 - "$out" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
files = sorted((out / "events/qli-virtual-pages").glob("rank-*.jsonl"))
assert files, "No verified C1 virtual-page calls at the final 256K chunk"
by_rank = {}
for path in files:
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(row["ratio"] == 1 and row["rows"] == 2048 and row["finalized_equal"] for row in records)
    ranks = {row["rank"] for row in records}
    assert len(ranks) == 1
    by_rank[ranks.pop()] = {"equal_calls": len(records), "cached_calls": sum(row["reused"] for row in records)}
wave = json.loads((out / "client/wave.json").read_text())
assert len(wave["requests"]) == 32 and wave["concurrency"] == 16
report = {"input_tokens": 262144, "output_tokens": 1024, "concurrency": 16,
          "requests": len(wave["requests"]), "dataset_sha256": wave["data_sha256"], "ranks": by_rank,
          "scope": "Paired native QLI differential in serving. Diagnostic verification is enabled."}
(out / "virtual-qli-verified.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
PY
