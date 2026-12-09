#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
probe=$(realpath -e -- "$3")
preceding=$(realpath -e -- "$4")
model=$(realpath -e -- "$5")
pool=$(realpath -e -- "$6")
legacy=$(realpath -e -- "$7")
receipt_tools=$(realpath -e -- "$8")
cd -- "$stage"
exec {guard}>pacing.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pacing.exit.next
    mv -f -- pacing.exit.next pacing.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$control/pacing.exit") == 0 && $(cat "$probe/probe.exit") == 0 ]]
previous=$(realpath -e -- "$(cat "$control/arm/active-run.path")")
deepinfer=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$deepinfer/deepinfer-pr285/single-run."* ]]
printf '%s\n' \
    "3048ef61a9bb6bb5f4b5e15edd8d582afbce138e995e085e97e2630834075273  $control/arm/run_yoco140_alltoall_any8.sh" \
    "8688b3b24552e95f622190c123de2293cf299531e9d555f476a64a861a794143  $control/candidate-native-cold128.json" \
    "b69e33835a55c79570b700c3a28a82db9e98c0062040fcbb04665128df15f4fb  $previous/aisbench/formal_131072_validated.json" \
    "3624106837d2630fcb3e0d1a6be7eadd49e82af9b343721f8636385c546f5525  $previous/fixed-answer-131072.json" \
    "5865bd743ebb5d388f92568ab5c87149a91f09ed904c9c56ca1421366231d6e2  $control/arm/attention_prefill_packed.py" \
    "4d3b2c815e16ec4a65f768ce4ee3533455928fb4c34c2282ac7402592611ffde  $probe/candidate.py" \
    "50d7c9f37bfe9580cf2be64ad0b46d03b073764cc81a2fea08bfd8cc5b1842ed  $probe/probe-receipt.json" |
    sha256sum --check --strict --quiet
(cd -- "$model" && sha256sum --check --strict --quiet "$deepinfer/model-controls.sha256")
(cd -- "$deepinfer" && sha256sum --check --strict --quiet peer-inputs.sha256)
(cd -- "$control" && sha256sum --check --strict --quiet pacing-inputs.sha256)

printf '%s\n' staging-cold128-packed-prefill-merge >pacing.phase
mkdir arm
while read -r _ filename; do
    cp -p -- "$control/$filename" "$filename"
done <"$control/pacing-inputs.sha256"
cp -p -- "$control/arm/run_yoco140_alltoall_any8.sh" arm/
cp -a --reflink=auto -- "$control/arm/packed-source" arm/
relative=packed-source/deepinfer/ascend_910c/ops/attention_prefill_packed.py
cmp -- "arm/$relative" "$control/arm/attention_prefill_packed.py"
cp -- "$probe/candidate.py" "arm/$relative"
cp -- "$probe/candidate.py" arm/attention_prefill_packed.py
(
    cd arm
    sha256sum attention_backend.py attention_prefill_packed.py "$relative" >packed-overlay.sha256
    sha256sum --check --strict --quiet packed-overlay.sha256
    python3 -B ../prepare_packed_merge_seed_helper.py seed_physical_ca.py seed_physical_ca.next.py
    mv -f -- seed_physical_ca.next.py seed_physical_ca.py
)
bash -n arm/run_yoco140_alltoall_any8.sh

printf '%s\n' waiting-for-ccl56-release >pacing.phase
pid=$(cat "$preceding/queue.pid")
deadline=$((SECONDS + 7200))
until [[ -s "$preceding/queue.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/queue.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$preceding/queue.exit") =~ ^[0-9]+$ ]]
[[ -z $(docker ps --filter "label=task18.run=task18-deepinfer-w8-ccl56-${preceding##*.}" --format '{{.Names}}') ]]

export TASK18_DEEPINFER_TASK_ROOT="$deepinfer" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=131072
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=131072 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf '%s\n' starting-primary-cold128-packed-prefill-merge >pacing.phase
bash arm/run_yoco140_alltoall_any8.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$deepinfer/deepinfer-pr285/single-run."* ]]
grep -Fq 'max_num_batched_tokens=8192' "$run/engine.log"
cmp -- "$previous/fixed-answer-131072.json" "$run/fixed-answer-131072.json"
test -s "$run/physical-ca-compile-seed.json"
test -n "$(find "$run/triton" -type f -name '*_merge_packed_pages*.npubin' -print -quit)"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$receipt_tools" \
    --reference-tools "$deepinfer/aisbench-tools" --profiles 131072 >candidate-native-cold128.json.next
mv -f -- candidate-native-cold128.json.next candidate-native-cold128.json
printf '%s\n' primary-cold128-packed-prefill-merge-formal-and-quality-verified >pacing.phase
