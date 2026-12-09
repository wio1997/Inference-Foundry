#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e -- "$1")
model=$(realpath -e -- "$2")
pool=$(realpath -e -- "$3")
tools=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$work"
exec {guard}>qualified-replay-queue.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >qualified-replay-queue.exit.next
    mv -f -- qualified-replay-queue.exit.next qualified-replay-queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat qualified-replay-queue.exit.before-cold64-oom) == 1 ]]
[[ $(cat qualified-replay-import.exit) == 1 ]]
runtime=$(realpath -e -- "$(cat xllm-qualified-replay.path)")
printf 'running-xllm-cold64-oom-recovery-and-remaining-tiers\n' >qualified-replay-queue.phase
bash "$tools/run_xllm_qualified_four_tiers.sh" "$runtime" "$model" "$pool" "$work" resume-cold64-oom
printf 'xllm-qualified-replay-complete\n' >qualified-replay-queue.phase
