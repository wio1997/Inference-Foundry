#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
model=${1:?Pinned W8A8 checkpoint directory is required}
pool=${2:?Shared device lock directory is required}
benchmark_lock=${3:?Shared AISBench lock is required}
exec {fd}>log/xllm-cann93-short-after-long-oom.lock
flock -n "$fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >log/xllm-cann93-short-after-long-oom.exit.next
  mv -f -- log/xllm-cann93-short-after-long-oom.exit.next log/xllm-cann93-short-after-long-oom.exit
}
trap finish EXIT
trap 'exit 143' TERM

prior=log/xllm-cann93-bench-resume.exit
deadline=$((SECONDS + 57000))
until [[ -s "$prior" ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 30
done
status=$(cat "$prior")
if [[ "$status" == 0 || "$status" == 130 || "$status" == 143 ]]; then
  exit "$status"
fi
[[ -s log/active-xllm-cann93-run.txt ]] || exit "$status"
previous=$(cat log/active-xllm-cann93-run.txt)
[[ "$previous" == "$root/xllm-cann93-run."* && -s "$previous/smoke-passed" ]] || exit "$status"
[[ -s log/xllm-cann93-device-resume.exit && $(cat log/xllm-cann93-device-resume.exit) == 0 &&
  "$previous/smoke-passed" -nt log/xllm-cann93-device-resume.exit ]] || exit "$status"
[[ -s "$previous/aisbench/phase_boundaries.jsonl" && ! -s "$previous/aisbench/formal_262144_validated.json" ]] || exit "$status"

python3 - "$previous/aisbench/phase_boundaries.jsonl" <<'PY' || exit "$status"
import json
import sys

with open(sys.argv[1]) as source:
    stages = [json.loads(line) for line in source]
sys.exit(0 if stages and all(row['input_tokens'] == 262144 for row in stages) else 1)
PY
grep -Eiq 'OutOfMemoryError|NPU out of memory' "$previous"/rank-*.log || exit "$status"
printf '%s\n' "$previous" >log/xllm-cann93-long-oom-parent.txt
TASK18_XLLM_BUILD_PHASE=xllm-cann93-device-resume timeout --kill-after=45 12900 \
  bash run_xllm_cann93_bench.sh "$model" "$pool" "$benchmark_lock" 32768 65536 131072
