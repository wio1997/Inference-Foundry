#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
previous=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
cd -- "$stage"
exec {guard}>sequence.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >sequence.exit.next
    mv -- sequence.exit.next sequence.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet sequence-inputs.sha256
pid=$(cat "$previous/formal.pid")
deadline=$((SECONDS + 14400))
printf 'waiting-current-deepinfer-tiers\n' >sequence.phase
until [[ -s "$previous/formal.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
cp -- "$previous/formal.exit" deepinfer-observed.exit
export TASK18_VLLM_SPEC4_PROFILES='32768 65536 262144'
printf 'starting-matched-vllm-tiers\n' >sequence.phase
bash ./run_spec4_on_reference_host.sh "$stage" "$model" "$pool" "$legacy" >reference-controller.log 2>&1
