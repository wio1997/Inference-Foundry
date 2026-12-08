#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
cd "$job"
exec {guard}>replay.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >replay.exit.next
    mv -f -- replay.exit.next replay.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'validating-cap256-predecessor\n' >replay.phase
root=$(realpath -- "$2")
prior=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
mode=${7:-decode-window}
case "$mode" in
    decode-window) test -s "$prior/stall-client-stop-request.txt"; expected_policy=0; headroom=0 ;;
    workspace-headroom) expected_policy=1; headroom=1 ;;
    *) exit 64 ;;
esac
prior_pid=$(cat "$prior/replay.pid")
deadline=$((SECONDS+240))
until [[ -s "$prior/replay.exit" ]]; do
    kill -0 "$prior_pid" || [[ -s "$prior/replay.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 5
done
[[ $(cat "$prior/replay.exit") != 0 ]]
old_stage=$(realpath -- "$(cat "$prior/cold256-stage.path")")
old=$(realpath -- "$(cat "$old_stage/run.path")")
[[ "$old" == "$root"/xllm-a3-pr3011-run.* && ! -s "$old/aisbench/formal_262144_validated.json" ]]
[[ $(cat "$old/exclusive-decode-opportunity.txt") == "$expected_policy" ]]
test -z "$(docker ps -q --filter "name=task18-xllm-${old##*/}")"
seed="$old_stage"
if [[ "$mode" == workspace-headroom ]]; then
    [[ $(cat "$prior/replay.exit") == 1 ]]
    grep -qF 'NPU out of memory. Tried to allocate 510.00 MiB' "$old/rank-4.log"
    grep -qF 'NPU out of memory. Tried to allocate 210.00 MiB' "$old/rank-6.log"
    seed=$(realpath -- "${8:?Verified cap256 warmup-seed stage required}")
    [[ "$seed" == "$root"/pr3011-cold-tier.* ]]
fi
client="task18-aisbench-${old##*/}"
if [[ $(docker inspect -f '{{.State.Running}}' "$client" 2>/dev/null || true) == true ]]; then
    [[ $(docker top "$client" -eo pid,comm | awk 'NR>1{print $2}') == sleep ]]
fi
runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
printf '%s\n' \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
    "$engine_sha  $seed/xllm" \
    "95c142f921a30bc4d048382cef21bb4faaeea0ee16efa83859d3dff762cf43c3  $seed/deepseek_v41.py" \
    "db292eb58ce123f2429d8fa12cf6e31938bd44c75b541d452ca2d38c4403679a  $seed/triton-seed/seed-manifest.json" \
    "c7b5b0a0561928e780ca7fb38bd6d1962583046f7e7a8326bc05740b494a413e  $seed/run_xllm_aisbench.py" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" |
    tee retry-inputs.sha256 | sha256sum --check --strict --quiet
(cd -- "$root" && sha256sum --check --strict --quiet workload.sha256)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
for tier in 32 64; do
    retained=$(realpath -- "$(cat "$prior/cold$tier-run.path")")
    [[ "$retained" == "$root"/xllm-a3-pr3011-run.* ]]
    test -s "$retained/fixed-answer-$((tier * 1024)).json"
    test -s "$retained/aisbench/formal_$((tier * 1024))_validated.json"
    printf '%s\n' "$retained" >"cold$tier-run.path"
done

stage=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
cp --reflink=auto --preserve=mode -- "$seed/xllm" "$stage/xllm"
cp -- "$seed/run_xllm_aisbench.py" "$stage/"
printf '%s\n' "$stage" >cold256-stage.path
printf 'running-cold256-cap256-%s\n' "$mode" >replay.phase
export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200 TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
TASK18_XLLM_PR3011_RUN_STAGE="$stage" TASK18_XLLM_PR3011_TRITON_SEED="$seed" \
    TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$seed/deepseek_v41.py" \
    TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm" TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha" \
    TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=1 TASK18_XLLM_PR3011_KV_HEADROOM="$headroom" \
    bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 262144 >cold256.log 2>&1
cp -- "$stage/run.path" cold256-run.path
printf 'all-replayed-tiers-exited-successfully\n' >replay.phase
