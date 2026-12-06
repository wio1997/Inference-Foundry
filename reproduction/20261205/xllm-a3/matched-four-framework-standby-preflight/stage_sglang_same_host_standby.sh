#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
data=$(realpath -- "$1")
model=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
cd -- "$root"
finish() {
    local status=$?
    printf '%s\n' "$status" >preflight.exit.next
    mv -f -- preflight.exit.next preflight.exit
}
trap finish EXIT
trap 'exit 143' TERM
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
for arm in stock fusion; do
    runtime="$root/$arm/runtime"
    python3 -B prepare_vllm_standby_reference.py "$runtime" "$data" "$model" "$pool" "$legacy" --engine sglang >"$arm/assets-preflight.json"
    python3 -B verify_vllm_reference_runtime.py "$runtime" "$model" "$data/manifest.json" --engine sglang >"$arm/benchmark-preflight.json"
    python3 -B verify_sglang_standby_argv.py "$runtime" "$model" "$arm" >"$arm/launch-preflight.json"
done
printf '%s\n' "$model" >model.path
printf '%s\n' "$pool" >pool.path
printf '%s\n' "$legacy" >legacy.path
