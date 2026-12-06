#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -- "$1")
model=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
prior=$(realpath -- "$5")
baseline=$(realpath -- "$6")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
[[ "$stage" == "$root/log/deepinfer-head32-quality."* && -d "$pool" && -d "$legacy" ]]
[[ "$prior" == "$root/log/sglang-qli-geometry."*"/run.exit" ]]
[[ "$baseline" == "$root/deepinfer-pr285/single-run."* && -s "$baseline/aisbench/formal_32768_validated.json" ]]
(cd -- "$stage" && sha256sum --check --quiet SHA256SUMS)
exec {guard_fd}>"$root/log/deepinfer-head32-quality.lock"
flock -n "$guard_fd"
finish() {
    local status=$?
    printf '%s\n' "$status" > "$stage/quality.exit.next"
    mv -f -- "$stage/quality.exit.next" "$stage/quality.exit"
}
trap finish EXIT
trap 'exit 143' TERM
deadline=$((SECONDS + 43200))
until [[ -s "$prior" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 45
done

for arm in stock online-softmax-head32; do
    if [[ "$arm" == stock ]]; then export TASK18_DEEPINFER_PREFILL_OVERLAY=; else
        export TASK18_DEEPINFER_PREFILL_OVERLAY="$stage/attention_prefill.py"
    fi
    export TASK18_DEEPINFER_TASK_ROOT="$root"
    export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
    export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=10800 TASK18_DEEPINFER_PHASE_SECONDS=1200
    export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
    export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION
    read -r TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION < "$baseline/gpu-memory-utilization.txt"
    unset TASK18_DEEPINFER_RETRY_PROFILES TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS
    timeout --kill-after=50 15300 bash "$stage/run_deepinfer_pr285_single.sh" "$model" "$pool" quality
    out=$(cat "$root/log/active-deepinfer-pr285-quality.txt")
    [[ "$out" == "$root/deepinfer-pr285/single-run."* && -s "$out/quality.json" ]]
    install -m 600 "$out/quality.json" "$stage/$arm.json"
done
python3 - "$stage" <<'PY'
import json, sys
from pathlib import Path
r=Path(sys.argv[1])
a,b=(json.loads((r/f"{key}.json").read_text()) for key in ("stock","online-softmax-head32"))
assert [x["variant"] for x in (a,b)]==["stock","online-softmax-head32"]
assert [x["input_fingerprint"] for x in a["cases"]]==[x["input_fingerprint"] for x in b["cases"]]
print(json.dumps({"stock_retrieved":sum(x["retrieved_only_expected_code"] for x in a["cases"]),
  "head32_retrieved":sum(x["retrieved_only_expected_code"] for x in b["cases"]),
  "paired":len(a["cases"]),"diagnostic_only":True},indent=2))
PY
