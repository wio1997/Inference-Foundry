#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
model=$(realpath -- "${1:?Frozen model is required}")
pool=$(realpath -- "${2:?Shared NPU pool locks are required}")
previous=$(realpath -- "${3:?Recorded DeepInfer campaign is required}")
wv_layout=${4:?Recorded Wv layout switch is required}
moe_layout=${5:?Recorded MoE layout switch is required}
[[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
[[ "$wv_layout" =~ ^[01]$ && "$moe_layout" =~ ^[01]$ ]]
phase=log/deepinfer-pr285-steady-retest
exec {guard_fd}>"$phase.lock"
flock -n "$guard_fd"
finish() {
  local rc=$?
  printf '%s\n' "$rc" >"$phase.exit.next"
  mv -f -- "$phase.exit.next" "$phase.exit"
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 43200))
while [[ ! -s log/deepinfer-graph-headroom.exit || ! -s log/sglang-256k-engram-off.exit ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 60
done

profiles=$(python3 - "$previous/aisbench" "${TASK18_DEEPINFER_TIMED_OUT_FORMAL_LENGTH:-}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
timed_out_length = int(sys.argv[2]) if sys.argv[2] else None
affected = []
for length in (32768, 65536, 131072, 262144):
    steady = True
    for phase, count in (('warmup', 16), ('formal', 32)):
        receipt = root / f'{phase}_{length}_validated.json'
        if not receipt.is_file() and phase == 'formal' and length == timed_out_length:
            steady = False
            continue
        data = json.loads(receipt.read_bytes())
        request = data['request']
        if (request['phase'], request['input_tokens'], request['successful'],
            request['output_tokens'], request['max_concurrency']) != (phase, length, count, 1024, 16):
            raise ValueError('Expected all original phases to complete before a cache-seeded retest')
        if not request['exact_actual_inputs_match_shared_dataset'] or not data['timing']['SQLite_contained_by_CLI_wall']:
            raise ValueError('Could not validate the original input and timing scope')
        steady = steady and data['steady_activity_passed']
    if not steady:
        affected.append(str(length))
print(' '.join(affected))
PY
)
[[ -n "$profiles" ]] || exit 0
printf '%s\n' "$profiles" >"$phase.profiles"
read -r utilization <"$previous/gpu-memory-utilization.txt"

source "$root/acquire_910c_node.sh"
snapshot="$phase.npu.txt"
while ((SECONDS < deadline)); do
  if timeout --kill-after=3 15 npu-smi info >"$snapshot.next" 2>/dev/null; then
    mv -f -- "$snapshot.next" "$snapshot"
    if task18_910c_node_idle "$snapshot" "${TASK18_MAX_IDLE_HBM_MIB:-16384}"; then
      status=0
      DEEPINFER_910C_CPU_WV_LAYOUT="$wv_layout" DEEPINFER_910C_CPU_MOE_LAYOUT="$moe_layout" \
        TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION="$utilization" TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=90 \
        TASK18_DEEPINFER_PHASE_SECONDS="${TASK18_DEEPINFER_PHASE_SECONDS:-1200}" \
        TASK18_DEEPINFER_SEED_RUN="$previous" TASK18_DEEPINFER_RETRY_PROFILES="$profiles" \
        timeout --kill-after=45 16500 bash run_deepinfer_pr285_single.sh "$model" "$pool" || status=$?
      [[ "$status" == 73 ]] || exit "$status"
    fi
  fi
  sleep 60
done
exit 75
