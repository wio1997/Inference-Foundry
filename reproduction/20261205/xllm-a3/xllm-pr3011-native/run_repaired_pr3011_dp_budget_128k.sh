#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
failed=$(realpath -- "$3")
stable=$(realpath -- "$4")
old_runner=$(realpath -- "$5")
model=$(realpath -- "$6")
pool=$(realpath -- "$7")
legacy=$(realpath -- "$8")
known_hosts=$(realpath -- "$9")
peer=${10}
remote_build=${11}
[[ "$stage" == "$root"/pr3011-cold-tier.* && "$failed" == "$root"/pr3011-cold-tier.* && "$stable" == "$root"/pr3011-cold-tier.* ]]
[[ $(cat "$failed/tier.exit") == 1 && $(cat "$stable/tier.exit") == 0 && "$(dirname -- "$old_runner")" == "$root" ]]
[[ "$remote_build" =~ ^/[^[:space:]\'\"]+/task-18-xllm-pr3011-fair-dspark-repair\.[A-Za-z0-9]+$ ]]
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

previous_run=$(realpath -- "$(cat "$failed/run.path")")
[[ "$previous_run" == "$root"/xllm-a3-pr3011-run.* ]]
grep -qF 'target worker must populate selected_embeddings on the speculative prefill path' "$previous_run/rank-8.log"
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$previous_run/container.id")" 2>/dev/null || true) != true ]]
net=(-n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -o "UserKnownHostsFile=$known_hosts")
deadline=$((SECONDS + 3600))
printf 'waiting-dspark-and-queue-cpu-fixtures\n' >tier.phase
until ssh "${net[@]}" "$peer" "test -s '$remote_build/build.exit'"; do
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
remote_status=$(ssh "${net[@]}" "$peer" "cat '$remote_build/build.exit'")
if [[ "$remote_status" != 0 ]]; then
    printf 'native-build-or-cpu-fixture-failed\n' >tier.phase
    exit 78
fi
ssh "${net[@]}" "$peer" "tar -C '$remote_build' -czf - xllm engine-build.json probe_context.log probe_queue.log" |
    tar --no-same-owner -xzf -
expected=$(python3 -B - <<'PY'
import json
from pathlib import Path
d = json.loads(Path("engine-build.json").read_bytes())
assert d["cpu_probes_passed"] and d["existing_exports_preserved"]
print(d["engine_sha256"])
PY
)
[[ $(sha256sum xllm | cut -d ' ' -f 1) == "$expected" ]]
cp -a --reflink=auto "$stable"/{deepseek_v41_engram.py,run_xllm_aisbench.py,stage_triton_warmup_seed.py,runtime,runtime_table,triton-seed} "$stage/"
runner="$root/run-pr3011-colocated-dp-dspark-${stage##*.}.sh"
python3 -B prepare_pr3011_colocated_dp_runner.py "$old_runner" "$runner" "$stable/deepseek_v41.py" "$stage/deepseek_v41.py" \
    --engine-sha256 "$expected"
bash -n "$runner"
sha256sum "$runner" deepseek_v41.py deepseek_v41_engram.py xllm >effective-source.sha256

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$stage/deepseek_v41_engram.py" TASK18_XLLM_PR3011_TRITON_SEED="$stage"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage/deepseek_v41.py" TASK18_XLLM_PR3011_KV_HEADROOM=1
printf 'starting-fair-dp-dspark-cold128\n' >tier.phase
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 131072
