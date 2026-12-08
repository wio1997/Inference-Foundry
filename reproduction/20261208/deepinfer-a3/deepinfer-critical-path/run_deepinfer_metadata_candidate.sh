#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
control=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
predecessor=$(realpath -- "$7")
[[ "$stage" == "$root/"* && "$control" == "$root/"*/original ]]
cd "$stage"
exec {guard}>candidate.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >candidate.exit.next
    mv -- candidate.exit.next candidate.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
[[ $(cat "${control%/*}/original.exit") == 0 ]]
[[ $(sha256sum "$control/run_deepinfer_pr285_single.sh" | cut -d ' ' -f 1) == 2fb526ed65d278e396a655924a467890569a3c8c87e237cf530dfafab1dcc8c2 ]]
(cd "$control" && sha256sum --check --strict --quiet packed-overlay.sha256)
cp -a --reflink=auto "$control" candidate
packed=attention_prefill_packed.py
original_sha=d1e41aac53d3bd9e63010b151022b8728e0db0b3ba58f962a478d013c6254d51
overlay_path="candidate/packed-source/deepinfer/ascend_910c/ops/$packed"
[[ $(sha256sum "$overlay_path" | cut -d ' ' -f 1) == "$original_sha" ]]
python3 -B prepare_conservative_packed_schedule.py "$control/$packed" "$packed"
cp -- "$packed" "candidate/$packed"
cp -- "$packed" "$overlay_path"
new_sha=$(sha256sum "$packed" | cut -d ' ' -f 1)
sed -i "s/^$original_sha /$new_sha /" candidate/packed-overlay.sha256
(cd candidate && sha256sum --check --strict --quiet packed-overlay.sha256)
printf '%s\n' "$new_sha" >candidate-model.sha256

printf 'waiting-preceding-xllm\n' >candidate.phase
pid=$(cat "$predecessor/tier.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$predecessor/tier.exit" ]]; do
    kill -0 "$pid"
    ((SECONDS < deadline)) || exit 75
    sleep 15
done

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=131072
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=7200 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/candidate" DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE=0
unset TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_ROUTING_OVERLAY TASK18_DEEPINFER_PREFILL_OVERLAY
unset TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS

printf 'starting-formal-cold128\n' >candidate.phase
pointer="$root/log/active-deepinfer-pr285-single.txt"
previous=$(cat "$pointer" 2>/dev/null || true)
status=0
timeout --kill-after=50 13000 bash candidate/run_deepinfer_pr285_single.sh "$model" "$pool" formal \
    >candidate.log 2>&1 || status=$?
run=$(cat "$pointer" 2>/dev/null || true)
if [[ "$run" == "$root/deepinfer-pr285/single-run."* && "$run" != "$previous" ]]; then
    printf '%s\n' "$run" >candidate.run
fi
exit "$status"
