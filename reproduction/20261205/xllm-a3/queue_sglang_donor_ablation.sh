#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
source_runtime=$(realpath -- "${1:?Scored SGLang fusion runtime is required}")
receipt=$(realpath -- "${2:?Accepted four-tier SGLang receipt is required}")
pool=$(realpath -- "${3:?Shared NPU pool lock directory is required}")
benchmark_lock=$(realpath -- "${4:?Shared AISBench lock is required}")
numeric=$(realpath -- "${5:?Verified fusion numerical receipt is required}")
ablation=${6:?Choose the donor ablation}
prior=${7:?Current same-node campaign terminal file is required}
[[ "$source_runtime" == "$root/sglang-fusion-inputs/two-donor-runtime."* ]]
[[ "$prior" == log/*.exit && -f "$benchmark_lock" ]]
case "$ablation" in
  engram-off|fuseep-off|mixed-chunk|prefill-delay) ;;
  *) exit 64 ;;
esac
phase="log/sglang-256k-$ablation"
exec {queue_fd}>"$phase.lock"
flock -n "$queue_fd"

finish() {
  local status=$?
  printf '%s\n' "$status" >"$phase.exit.next"
  mv -- "$phase.exit.next" "$phase.exit"
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 43200))
until [[ -s "$prior" ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 60
done

source "$root/acquire_910c_node.sh"
snapshot="$phase.npu.txt"
runtime=
while ((SECONDS < deadline)); do
  if timeout --kill-after=3 15 npu-smi info >"$snapshot.next" 2>/dev/null; then
    mv -f -- "$snapshot.next" "$snapshot"
    if task18_910c_node_idle "$snapshot" "${TASK18_MAX_IDLE_HBM_MIB:-16384}"; then
      if [[ -z "$runtime" ]]; then
        runtime=$(ionice -c 3 nice -n 15 python3 - "$source_runtime" "$receipt" "$root/sglang-fusion-inputs" <<'PY'
from pathlib import Path
import sys
from stage_sglang_two_donor_runtime import restage_fusion
print(restage_fusion(*(Path(name) for name in sys.argv[1:])))
PY
)
        printf '%s\n' "$runtime" >"$phase.runtime"
      fi
      status=0
      TASK18_SGLANG_DONOR_ABLATION="$ablation" TASK18_SGLANG_DEVICE_WAIT_SECONDS=90 \
        timeout --kill-after=45 12300 bash run_sglang_two_donor_smoke.sh \
          "$runtime" "$pool" "$benchmark_lock" "$numeric" || status=$?
      [[ "$status" == 73 && ! -e "$runtime/baseline/sglang/server.log" ]] || exit "$status"
    fi
  fi
  sleep 60
done
exit 75
