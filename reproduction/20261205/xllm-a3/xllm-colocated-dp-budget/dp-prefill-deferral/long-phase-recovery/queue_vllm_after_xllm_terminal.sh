#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
model=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
cd "$root"
phase=log/vllm-peer-reference-after-xllm
exec {guard}>"$phase.queue.lock"
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >"$phase.exit.next"
    mv -f -- "$phase.exit.next" "$phase.exit"
}
trap finish EXIT
trap 'exit 143' TERM

acl=$(cat log/active-v41-acl-candidate.txt)
run=$(cat log/active-xllm-v41-acl-trial.txt)
[[ "$acl" == "$root/log/v41-acl-candidate.repaired."* && "$run" == "$root/xllm-v41-acl-trial."* ]]
read -r engine_sha <"$acl/engine.sha256"
read -r measured_engine _ <"$run/build.sha256"
[[ "$engine_sha" =~ ^[0-9a-f]{64}$ && "$engine_sha" == "$measured_engine" ]]
deadline=$((SECONDS+43200))
until [[ -s "$acl/trial-driver/trial.exit" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 60
done
status=$(cat "$acl/trial-driver/trial.exit")
[[ "$status" =~ ^[0-9]+$ ]]
if [[ -s "$run/container.id" ]]; then
    running=$(docker inspect --format '{{.State.Running}}' "$(cat "$run/container.id")" 2>/dev/null || true)
    [[ "$running" != true ]]
fi
printf 'Matched reference follows xLLM terminal status %s, engine %s\n' "$status" "$engine_sha"

touch "$phase.benchmark.lock"
TASK18_LEGACY_NPU_LOCK_DIR="$legacy" bash "$root/run_vllm_reference_single.sh" "$model" "$pool" "$phase.benchmark.lock"
