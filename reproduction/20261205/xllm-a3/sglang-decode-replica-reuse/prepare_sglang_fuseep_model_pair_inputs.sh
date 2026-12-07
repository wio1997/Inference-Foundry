#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
source=$(realpath -- "$2")
accepted=$(realpath -- "$3")
ep16=$(realpath -- "$4")
cd -- "$stage"
test ! -e preflight.exit
python3 -B prepare_sglang_fuseep_model_pair.py "$source" "$accepted" "$ep16" "$stage" >launch-preflight.json.next
mv launch-preflight.json.next launch-preflight.json
python3 -c 'import json; print(json.load(open("launch-preflight.json"))["model"])' >model.path
model=$(cat model.path)
for split in 22 5; do
    arm="$stage/split-$split"
    runtime=$(cat "$arm/runtime.path")
    python3 -B verify_vllm_reference_runtime.py "$runtime" "$model" "$source/datasets/manifest.json" \
        --engine sglang >"$arm/benchmark-preflight.json"
    bash -n "$arm/launch.sh"
done
sha256sum ./*.py ./*.sh split-*/launch.sh split-*/runtime.path split-*/name launch-preflight.json model.path >SHA256SUMS
sha256sum split-*/two-donor-runtime.*/continuation_G95_replica_model_fix_20261115/candidate/fuseep_dsv41.py >>SHA256SUMS
printf '0\n' >preflight.exit
