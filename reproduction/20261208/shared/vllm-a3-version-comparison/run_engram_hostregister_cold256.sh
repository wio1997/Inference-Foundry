#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
complete=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM
[[ $(cat "$complete/comparison.exit") == 0 ]]
python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["eight_raw_request_phases_verified"] and len(d["profiles"])==4' "$complete/version-audit.log"
printf 'staging-hostregister-cold256\n' >trial.phase
python3 -B "$complete/prepare_vllm_034_arm.py" "$reference" "$job/arm" "$model" >serving-contrast.json
docker run --rm --runtime runc --network none --cpus 1 --memory 160m --entrypoint cat \
    sha256:f30513eb86a63b9d68a25ed4d3c0a4af508e5b98bf934d1cb174f219ac9d5a30 \
    /vllm-workspace/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py >original-model.py
python3 -B prepare_engram_hostregister.py "$job/arm" "$complete/arm" original-model.py >hostregister-launch-review.json
export TASK18_VLLM_SPEC4_PROFILES=262144 TASK18_MAX_IDLE_HBM_MIB=4096
printf 'running-hostregister-cold256\n' >trial.phase
bash arm/run_spec4_on_reference_host.sh "$job/arm" "$model" "$pool" "$legacy" >formal-controller.log 2>&1
[[ $(cat arm/reference.exit) == 0 ]]
printf 'hostregister-cold256-collected\n' >trial.phase
