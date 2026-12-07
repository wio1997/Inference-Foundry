#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
model=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
pair=$(realpath -- "$5")
registration=$(realpath -- "$6")
cd "$root"
exec {guard}>log/cold32.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >log/cold32.exit.next
    mv -- log/cold32.exit.next log/cold32.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat intake.exit) == 0 && -s source-handoff.txt ]]
sha256sum --check --strict --quiet runner-ready.sha256
printf 'waiting-local-sglang-pair\n' >log/cold32.phase
exec {pair_guard}<"$pair/pair.lock"
flock -s -w 21600 "$pair_guard"
test -s "$pair/pair.exit"
exec {pair_guard}<&-

printf 'waiting-local-engram-probe\n' >log/cold32.phase
probe_pid=$(cat "$registration/registration.pid")
deadline=$((SECONDS + 900))
until [[ -s "$registration/registration.exit" ]]; do
    if ! kill -0 "$probe_pid" 2>/dev/null; then
        break
    fi
    ((SECONDS < deadline)) || exit 75
    sleep 10
done

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200
printf 'starting-cold32\n' >log/cold32.phase
bash run_xllm_cann93_bench.sh "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768
