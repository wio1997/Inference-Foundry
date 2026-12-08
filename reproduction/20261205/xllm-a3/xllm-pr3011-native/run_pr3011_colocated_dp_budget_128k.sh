#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
previous=$(realpath -- "$3")
old_runner=$(realpath -- "$4")
model=$(realpath -- "$5")
pool=$(realpath -- "$6")
legacy=$(realpath -- "$7")
[[ "$stage" == "$root"/pr3011-cold-tier.* && "$previous" == "$root"/pr3011-cold-tier.* ]]
[[ $(cat "$previous/tier.exit") == 0 && "$(dirname -- "$old_runner")" == "$root" ]]
cd -- "$stage"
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
prior_run=$(realpath -- "$(cat "$previous/run.path")")
[[ "$prior_run" == "$root"/xllm-a3-pr3011-run.* ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$prior_run/container.id")" 2>/dev/null || true) != true ]]
test -s "$prior_run/aisbench/formal_131072_validated.json"
cp -a --reflink=auto "$previous"/{deepseek_v41_engram.py,run_xllm_aisbench.py,stage_triton_warmup_seed.py,runtime,runtime_table,triton-seed} "$stage/"
(
    cd runtime_table
    sha256sum --check --strict "$prior_run/swa-runtime-table.sha256"
)
[[ $(sha256sum deepseek_v41_engram.py | cut -d ' ' -f 1) == abaac5f8c9e505b0f59917802455e488f53ac76c07485a223ef5445984bbbd2f ]]
new_runner="$root/run-pr3011-colocated-dp-${stage##*.}.sh"
python3 -B prepare_pr3011_colocated_dp_runner.py "$old_runner" "$new_runner" "$previous/deepseek_v41.py" "$stage/deepseek_v41.py"
bash -n "$new_runner"
sha256sum "$new_runner" deepseek_v41.py deepseek_v41_engram.py >effective-source.sha256

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$stage/deepseek_v41_engram.py" TASK18_XLLM_PR3011_TRITON_SEED="$stage"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py" TASK18_XLLM_PR3011_KV_HEADROOM=1
bash "$new_runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 131072
