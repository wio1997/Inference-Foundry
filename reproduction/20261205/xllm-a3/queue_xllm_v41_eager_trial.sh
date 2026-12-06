#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -- "$1")
candidate=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
selected=${TASK18_XLLM_SELECTED_KEY_PREFILL_OVERLAY:-}
if [[ -n "$selected" ]]; then
    [[ "$candidate" == "$root/log/v41-acl-candidate."* && "$stage" == "$candidate/selected-prefill-driver" ]]
    [[ "$selected" == "$stage/attention_prefill_csa2.py" ]]
else
    [[ "$stage" == "$candidate/trial-driver" ]]
fi
case "$candidate" in
    "$root/log/v41-eager-candidate."*)
        trial_env=("TASK18_XLLM_EAGER_TRIAL_STAGE=$candidate")
        predecessor=
        ;;
    "$root/log/v41-acl-candidate."*)
        trial_env=("TASK18_XLLM_ACL_TRIAL_STAGE=$candidate")
        eager=$(cat "$root/log/active-v41-eager-candidate.txt")
        [[ "$eager" == "$root/log/v41-eager-candidate."* ]]
        predecessor="$eager/trial-driver/trial.exit"
        if [[ -n "$selected" ]]; then
            predecessor="$candidate/trial-driver/trial.exit"
            trial_env+=("TASK18_XLLM_SELECTED_KEY_PREFILL_OVERLAY=$selected")
        fi
        ;;
    *) exit 64 ;;
esac
finish() {
    local code=$?
    printf '%s\n' "$code" >"$stage/trial.exit.next"
    mv -f -- "$stage/trial.exit.next" "$stage/trial.exit"
}
trap finish EXIT
trap 'exit 143' TERM
deadline=$((SECONDS+3600))
while [[ ! -s "$candidate/build.exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    ps -p "$(cat "$candidate/build.pid")" -o pid= >/dev/null || exit 76
    sleep 15
done
[[ $(cat "$candidate/build.exit") == 0 ]]
if [[ -n "$predecessor" ]]; then
    deadline=$((SECONDS+21600))
    until [[ -s "$predecessor" ]]; do
        (( SECONDS < deadline )) || exit 75
        sleep 30
    done
fi
if [[ -n "$selected" ]]; then
    [[ -s "$stage/cpu.exit" && $(cat "$stage/cpu.exit") == 0 ]]
    [[ $(cat "$predecessor") == 0 ]]
fi
exec {guard_fd}>"$root/log/xllm-v41-eager-trial.queue.lock"
flock -n "$guard_fd"
[[ -s "$candidate/engine.sha256" && -s "$candidate/package-ready.txt" ]]
hash_state=$(cat "$candidate/trial-engram-state.path")
[[ "$hash_state" == "$candidate/engram-state."*"/engram_hash_state.bin" ]]
[[ -s "$hash_state" && -s "${hash_state%.bin}.json" ]]
printf '%s  %s\n' 43d3b2bc55626893d59275b32e04068c0fc916f5c382eb91de73bdbade9c88f7 "$model/config.json" | sha256sum -c --quiet
index="$model/quant_model_weights.safetensors.index.json"
printf '%s  %s\n' c32977056a3e8bb17d2330d566020f49ff65facb022c25035b8d3fcf5d2af3a2 "$index" | sha256sum -c --quiet
python3 - "$model" "$index" <<'JSON_CHECK'
import json
from pathlib import Path
import sys

model, index = map(Path, sys.argv[1:])
shards = set(json.loads(index.read_text())["weight_map"].values())
assert len(shards) == 142
assert all((model / name).is_file() for name in shards)
JSON_CHECK
test -s "$root/acquire_910c_node.sh"
for helper in run_xllm_cann93_bench.sh launch_xllm_pr2844_ranks.sh prepare_xllm_context.py; do
    install -m 700 -- "$stage/$helper" "$root/$helper.next"
    mv -f -- "$root/$helper.next" "$root/$helper"
done
touch -- "$stage/bench.lock"
env "${trial_env[@]}" XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root" \
    TASK18_XLLM_ENGRAM_HASH_STATE="$hash_state" TASK18_LEGACY_NPU_LOCK_DIR="$legacy" \
    TASK18_XLLM_DEVICE_WAIT_SECONDS=14400 bash "$root/run_xllm_cann93_bench.sh" "$model" "$pool" "$stage/bench.lock"
