#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
source_runtime=$(realpath -- "$2")
receipt=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
prior=$(realpath -- "$6")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
[[ "$stage" == "$root/log/sglang-qli-geometry.virtual-service."* ]]
[[ "$source_runtime" == "$root/sglang-fusion-inputs/two-donor-runtime."* ]]
[[ "$prior" == "$root/log/deepinfer-head32-quality."*"/quality.exit" ]]
[[ -d "$pool" && -d "$legacy" ]]
(cd "$stage" && sha256sum --check --quiet SHA256SUMS)
exec 8>"$root/log/sglang-qli-virtual-service.lock"
flock -n 8
finish() {
    local status=$?
    printf '%s\n' "$status" >"$stage/run.exit.next"
    mv -f "$stage/run.exit.next" "$stage/run.exit"
}
trap finish EXIT
trap 'exit 143' TERM

parent="$root/sglang-diagnostic-inputs"
tools="$parent/trace-tools"
runtime=$(ionice -c 3 nice -n 15 python3 - "$source_runtime" "$receipt" "$parent" <<'PY'
from pathlib import Path
import sys
from stage_sglang_two_donor_runtime import restage_fusion
print(restage_fusion(*(Path(n) for n in sys.argv[1:])))
PY
)
printf '%s\n' "$runtime" >"$stage/runtime.path"
export TASK18_SGLANG_TRACE_ROOT="$root"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_SGLANG_QLI_VIRTUAL_OVERLAY="$stage"
export TASK18_SGLANG_TRACE_DEVICE_WAIT_SECONDS=10800
unset TASK18_SGLANG_PREFILL_PROFILE_STEP TASK18_SGLANG_DP_SPEC_PREFILL_COORDINATION TASK18_SGLANG_DP_ENGRAM_OVERLAY TASK18_SGLANG_DP_SPARSE_OVERLAY TASK18_SGLANG_QLI_WORK_OVERLAY
TASK18_SGLANG_TRACE_DRY_RUN=1 bash "$stage/run_sglang_mixed_trace.sh" "$runtime" "$pool" "$tools" 262144 isolated
cp "$stage/artifact.path" "$stage/verified-launch.path"

deadline=$((SECONDS + 43200))
retry_exit="${prior%/*}/retry-wrapper.exit"
while [[ ! -s "$prior" && ! -s "$retry_exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    sleep 45
done
timeout --kill-after=60 15000 bash "$stage/run_sglang_mixed_trace.sh" "$runtime" "$pool" "$tools" 262144 isolated
out=$(cat "$stage/artifact.path")
[[ "$out" == "$runtime/mixed-trace."* ]]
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
    assert all(x["ratio"] == 1 and x["rows"] == 2048 and x["finalized_equal"] for x in records)
    ranks = {x["rank"] for x in records}
    assert len(ranks) == 1
    by_rank[ranks.pop()] = {"equal_calls": len(records), "cached_calls": sum(x["reused"] for x in records)}
wave = json.loads((out / "client/wave.json").read_text())
assert len(wave["requests"]) == 32 and wave["concurrency"] == 16
report = {"input_tokens": 262144, "output_tokens": 1024, "concurrency": 16,
          "requests": len(wave["requests"]), "dataset_sha256": wave["data_sha256"], "ranks": by_rank,
          "scope": "Paired native QLI differential in serving. No formal timing with verification enabled."}
(out / "virtual-qli-verified.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
PY
