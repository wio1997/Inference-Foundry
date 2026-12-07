#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
input_tokens=${6:?Input token count required}
[[ "$input_tokens" =~ ^(32768|65536|131072|262144)$ && "$stage" == "$root/matched-tier."* ]]
cd "$stage"
exec {guard}>tier.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >tier.exit.next
    mv -- tier.exit.next tier.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
[[ $(sha256sum "$root/runner-ready.sha256" | cut -d ' ' -f 1) == 1a335bb1219710fe6b7d312b415a7384556c2cd1b0c25c98c1b5c6e106f9da5f ]]
(cd "$model" && sha256sum --check --strict --quiet "$stage/model-controls.sha256")
[[ $(sha256sum deepseek_v41_engram.py | cut -d ' ' -f 1) == 8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603 ]]

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$stage/deepseek_v41_engram.py"
printf 'checking-package-and-acquiring-node\n' >tier.phase
bash "$root/run-pr3011-matched-tier-bench.sh" "$model" "$pool" "$root/log/cold32-benchmark.lock" "$input_tokens"
