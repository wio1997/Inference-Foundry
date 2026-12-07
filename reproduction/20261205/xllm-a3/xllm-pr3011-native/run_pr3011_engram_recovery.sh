#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
probe=$(realpath -- "$6")
[[ "$stage" == "$root/engram-eager-recovery."* ]]
cd "$stage"
exec {guard}>recovery.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >recovery.exit.next
    mv -- recovery.exit.next recovery.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet recovery-inputs.sha256
[[ $(cat cpu.exit) == 0 && $(cat "$root/log/cold32.exit") == 1 ]]
failed=$(realpath -- "$(cat failed-run.path)")
[[ "$failed" == "$root/xllm-a3-pr3011-run."* && -s "$failed/draft-verification.json" ]]
grep -Fq 'deepseek_v41_engram.py(783): forward' "$failed"/rank-*.log
grep -Fq 'Tried to allocate 1.25 GiB' "$failed"/rank-*.log
[[ ! -s "$failed/aisbench/warmup_32768_validated.json" ]]

printf 'waiting-local-engram-probe\n' >recovery.phase
probe_pid=$(cat "$probe/registration.pid")
deadline=$((SECONDS + 900))
until [[ -s "$probe/registration.exit" ]]; do
    if ! kill -0 "$probe_pid" 2>/dev/null; then
        break
    fi
    ((SECONDS < deadline)) || exit 75
    sleep 10
done

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$stage/deepseek_v41_engram.py"
printf 'starting-cold32\n' >recovery.phase
bash "$root/run-cold32-engram-recovery.sh" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768
