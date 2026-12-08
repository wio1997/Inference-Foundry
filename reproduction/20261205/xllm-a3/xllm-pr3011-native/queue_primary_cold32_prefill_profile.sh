#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
prior=$(realpath -e -- "$2")
predecessor=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
cd -- "$job"
exec {guard}>profile.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >profile.exit.next
    mv -f -- profile.exit.next profile.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict upload.sha256
[[ $(cat "$prior/trace.exit") == 0 ]]
read -r runner_sha runner <"$prior/trace-launcher.sha256"
[[ "$runner_sha" == 879cc2ecb81e1deba25f03d236ae5d519932027b798a76aea05e2a8d60aeab90 ]]
root=$(dirname -- "$runner")
rank_source="$root/launch_xllm_pr2844_ranks.sh"
dataset="$root/datasets-verified/warmup_input_32768.jsonl"
seed="$root/pr3011-triton-seed.MbGYxJ"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=4c653544d82250a2e9e0ad3d6fec02166812dc33a224e4680def2c4b2816b675
printf '%s\n' \
    "$runner_sha  $runner" \
    "1c14db441013e759a355c2e265b136136f92d2347596e3d8a5343b085830fb30  $rank_source" \
    "996f6296016c9736c87d4cd76c659a973fde0ac469fc3142ad4df9a291d63c2e  $dataset" \
    "7c470e10bd0d3aa02bde3c70fb941eb4221d679c562789014d93c48227879917  $seed/triton-seed/seed-manifest.json" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" \
    "$engine_sha  $prior/xllm" | sha256sum --check --strict
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

# Prepare the isolated launcher while the existing benchmark still owns the node.
stage=$(mktemp -d -- "$root/pr3011-cold-tier.XXXXXX")
cp --reflink=auto --preserve=mode -- "$prior/xllm" "$stage/xllm"
printf '%s\n' "$stage" >cold32-profile-stage.path
launcher="$root/run-pr3011-cold32-prefill-device-profile-${stage##*.}.sh"
rank_launcher="$stage/launch-ranks-prefill-profile.sh"
python3 -B - "$runner" "$rank_source" "$launcher" "$rank_launcher" "$job" "$dataset" <<'PY'
from pathlib import Path
import shlex
import sys

source, rank_source, launcher, rank_launcher, job, dataset = map(Path, sys.argv[1:])
rank_text = rank_source.read_text()
anchor = 'for rank in $(seq 0 15); do'
assert rank_text.count(anchor) == 1 and '--enable_online_profile=' not in rank_text
with rank_launcher.open('x') as out:
    out.write(rank_text.replace(anchor, 'mkdir -p "$XLLM_RUN_DIR/profile"\n'
        'common+=(--enable_online_profile=true --profile_backend=ascend "--profile_dir=$XLLM_RUN_DIR/profile")\n\n'
        + anchor))

body = source.read_text()
rank_path = '"$XLLM_TASK_ROOT/launch_xllm_pr2844_ranks.sh"'
assert body.count(rank_path) == 2
# The command is embedded in a single-quoted Docker entrypoint; path names are
# from the task's existing root and mktemp and exclude shell metacharacters.
rank_path_new = str(rank_launcher)
assert all(ch.isascii() and (ch.isalnum() or ch in '/._-') for ch in rank_path_new)
body = body.replace(rank_path, '"' + rank_path_new + '"')
end = 'date -Iseconds >"$run/smoke-passed"\n'
assert body.count(end) == 1
head, _, tail = body.partition(end)
assert 'benchmark_client=' in tail
with launcher.open('x') as out:
    out.write(head + end + 'timeout --kill-after=15 320 python3 -B '
              + shlex.quote(str(job / 'collect_xllm_cold32_prefill_profile.py'))
              + ' "$run" ' + shlex.quote(str(dataset)) + '\n')
PY
bash -n "$launcher"
bash -n "$rank_launcher"
sha256sum "$launcher" "$rank_launcher" >profile-launchers.sha256

printf 'waiting-for-primary-deepinfer-cold64-any8-terminal\n' >profile.phase
pid=$(cat "$predecessor/pacing.pid")
deadline=$((SECONDS+21600))
until [[ -s "$predecessor/pacing.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/pacing.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$predecessor/pacing.exit") == 0 ]] || exit 77

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0 TASK18_XLLM_DEVICE_WAIT_SECONDS=2700
export TASK18_XLLM_PR3011_RUN_STAGE="$stage" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm"
export TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha" TASK18_XLLM_PR3011_TRITON_SEED="$seed"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
printf 'capturing-primary-cold32-first-wave-device-timeline\n' >profile.phase
bash "$launcher" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768 >profile-runner.log 2>&1
run=$(realpath -e -- "$(cat "$stage/run.path")")
printf '%s\n' "$run" >cold32-profile-run.path
test -s "$run/cold32-prefill-profile-capture.json"
printf 'primary-cold32-first-wave-device-timeline-captured\n' >profile.phase
