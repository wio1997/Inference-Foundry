#!/usr/bin/env bash
set -euo pipefail
umask 077

queue=$(realpath -- "$1")
root=$(realpath -- "$2")
model=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
known_hosts=$(realpath -- "$6")
peer=$7
relay=$8
[[ "$peer" =~ ^[A-Za-z0-9.]+$ && "$relay" =~ ^/[A-Za-z0-9_./-]+$ ]]
cd -- "$queue"
exec {guard}>replay.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >replay.exit.next
    mv -f -- replay.exit.next replay.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet replay-inputs.sha256

pid=$(cat "$root/queue.pid")
deadline=$((SECONDS + 43200))
printf 'waiting-for-same-host-repaired-cold128\n' >replay.phase
until [[ -s "$root/queue.exit" ]]; do
    kill -0 "$pid" || [[ -s "$root/queue.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
if [[ $(cat "$root/queue.exit") != 0 ]]; then
    printf 'classify-predecessor-container-exit-before-reuse\n' >replay.phase
    exit 76
fi

printf 'verifying-profile-specific-runtime-and-seeds\n' >replay.phase
net=(-n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=6 -o "UserKnownHostsFile=$known_hosts")
for archive in cold32.tar.zst cold256.tar.zst; do
    ssh "${net[@]}" "$peer" "cat '$relay/$archive'" >"$archive.next"
    mv -f -- "$archive.next" "$archive"
done
sha256sum --check --strict --quiet relay-archives.sha256
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd "$root" && sha256sum --check --strict --quiet workload.sha256)

stage32="$root/pr3011-triton-seed.MbGYxJ"
stage256="$root/pr3011-cold-tier.Anrq2y"
[[ ! -e "$stage32" && ! -e "$stage256" && ! -e "$root/run-cold32-seeded.sh" ]]
for archive in cold32.tar.zst cold256.tar.zst; do
    tar --use-compress-program=unzstd --no-same-owner --touch -xf "$archive" -C "$root"
done
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine256=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
{
    printf '%s  %s\n' 7c470e10bd0d3aa02bde3c70fb941eb4221d679c562789014d93c48227879917 "$stage32/triton-seed/seed-manifest.json"
    printf '%s  %s\n' acf342f106246a82be6b32c7a4916b1dcaf680efd2ba50c1b8a277037fb7fe73 "$root/run-cold32-seeded.sh"
    printf '%s  %s\n' 8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603 "$engram"
    printf '%s  %s\n' "$engine256" "$stage256/xllm"
    printf '%s  %s\n' 408c675e35a3dfb236ea5e8e9cf2ea60480b463916f9bcc264bb7809e3b7d521 "$stage256/deepseek_v41.py"
    printf '%s  %s\n' 31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6 "$root/run-pr3011-decode-opportunity-Anrq2y.sh"
    printf '%s  %s\n' 561cb43b581d47970e7d231ac3a285d1ec8027fe4d2f6c1e8c6b8e4a2e3baf23 "$stage256/triton-seed/seed-manifest.json"
} | sha256sum --check --strict --quiet

stage64=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
printf '%s\n' "$stage64" >cold64-stage.path
runner64="$root/run-pr3011-replay-eager-mega-65536.sh"
install -m 600 run-pr3011-replay-eager-mega-65536.sh "$runner64"
mkdir "$stage64/warmup"
install -m 600 run_xllm_aisbench.py "$stage64/run_xllm_aisbench.py"
install -m 600 run_xllm_aisbench.py "$stage64/warmup/run_xllm_aisbench.py"
install -m 600 run_pr3011_cold_tier.sh "$stage64/run_pr3011_cold_tier.sh"
install -m 600 "$stage32/stage_triton_warmup_seed.py" "$stage64/stage_triton_warmup_seed.py"
python3 -B prepare_pr3011_eager_mega_moe.py \
    "$root/reference-images/xllm-a3-pr3011/package/xllm/python/models/deepseek_v41.py" "$stage64/deepseek_v41.py"
printf '%s  %s\n' 621532fa99dbc5cf139023361f55cc11d27b42319a2cd34b10dfb106872d282b "$stage64/deepseek_v41.py" |
    sha256sum --check --strict --quiet
(cd "$stage64" && sha256sum deepseek_v41.py run_pr3011_cold_tier.sh stage_triton_warmup_seed.py \
    run_xllm_aisbench.py warmup/run_xllm_aisbench.py "$runner64" >inputs.sha256)

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
lock="$root/log/cold32-benchmark.lock"
printf 'starting-same-host-xllm-cold32\n' >replay.phase
TASK18_XLLM_PR3011_TRITON_SEED="$stage32" bash "$root/run-cold32-seeded.sh" "$model" "$pool" "$lock" 32768 >cold32.log 2>&1
cp -- "$root/log/active-xllm-a3-pr3011-run.txt" cold32-run.path

printf 'starting-same-host-xllm-cold64\n' >replay.phase
TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage64/deepseek_v41.py" \
    bash "$stage64/run_pr3011_cold_tier.sh" "$root" "$stage64" "$runner64" "$model" "$pool" "$legacy" "$engram" 65536 >cold64.log 2>&1
cp -- "$stage64/formal/run.path" cold64-run.path

printf 'starting-same-host-xllm-cold256\n' >replay.phase
TASK18_XLLM_PR3011_RUN_STAGE="$stage256" TASK18_XLLM_PR3011_TRITON_SEED="$stage256" \
TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$stage256/deepseek_v41.py" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage256/xllm" \
TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine256" TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0 \
    bash "$root/run-pr3011-decode-opportunity-Anrq2y.sh" "$model" "$pool" "$lock" 262144 >cold256.log 2>&1
cp -- "$stage256/run.path" cold256-run.path
printf 'all-replayed-tiers-exited-successfully\n' >replay.phase
