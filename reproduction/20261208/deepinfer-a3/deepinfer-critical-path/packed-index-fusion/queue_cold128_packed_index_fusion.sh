#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
packed_manifest=$(realpath -e -- "$3")
predecessor=$(realpath -e -- "$4")
probe=$(realpath -e -- "$5")
model=$(realpath -e -- "$6")
pool=$(realpath -e -- "$7")
legacy=$(realpath -e -- "$8")
receipt_tools=$(realpath -e -- "$9")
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

[[ $(cat "$control/pacing.exit") == 0 && $(cat "$probe/index-fusion-probe.exit") == 0 ]]
sha256sum --check --strict upload.sha256
previous=$(realpath -e -- "$(cat "$control/arm/active-run.path")")
deepinfer=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$deepinfer/deepinfer-pr285/single-run."* && $(cat "$deepinfer/queue.exit") == 0 ]]
printf '%s\n' \
    "857451047ade93de09917dbc6d98a70df12732ac4575d5eea5a522649db1ea1e  $control/pacing-inputs.sha256" \
    "8688b3b24552e95f622190c123de2293cf299531e9d555f476a64a861a794143  $control/candidate-native-cold128.json" \
    "3048ef61a9bb6bb5f4b5e15edd8d582afbce138e995e085e97e2630834075273  $control/arm/run_yoco140_alltoall_any8.sh" \
    "834e386899cfa77cfbc54c0175281c09adea577b66f89677972e60f0d92e0e08  $packed_manifest" \
    "b69e33835a55c79570b700c3a28a82db9e98c0062040fcbb04665128df15f4fb  $previous/aisbench/formal_131072_validated.json" \
    "a1f081358020dd9af0d42d27c2a8f5324a7dba68796012819c30566300e00377  $previous/aisbench/measurement_scope.json" \
    "3624106837d2630fcb3e0d1a6be7eadd49e82af9b343721f8636385c546f5525  $previous/fixed-answer-131072.json" \
    "b2b7002f309564b211a4a1120cbe640be5d641d894a3ced636aa38ede5cd5eca  $probe/candidate.py" \
    "100d0f6d05dd47d809981992674d792c9502717a0647d2c92d937c72f34156aa  $probe/packed_index_fusion.py" \
    "f141160cc60a86515b9f5bd3eb06b2b22024fdcf9c2e66133685a8266952936b  $probe/index-fusion-probe-receipt.json" |
    sha256sum --check --strict
(cd -- "$model" && sha256sum --check --strict --quiet "$deepinfer/model-controls.sha256")
(cd -- "$deepinfer" && sha256sum --check --strict --quiet peer-inputs.sha256)
(cd -- "$control" && sha256sum --check --strict --quiet pacing-inputs.sha256)
(cd -- "$control/arm/packed-source" && sha256sum --check --strict --quiet "$packed_manifest")

printf 'staging-cold128-packed-index-fusion\n' >pacing.phase
mkdir arm
while read -r _ rel; do
    cp -p -- "$control/$rel" "$rel"
done <"$control/pacing-inputs.sha256"
cp -a --reflink=auto -- "$control/arm/packed-source" arm/
(cd -- arm/packed-source && sha256sum --check --strict --quiet "$packed_manifest")
target=arm/packed-source/deepinfer/ascend_910c/ops/attention_prefill_packed.py
helper=arm/packed-source/packed_index_fusion.py
[[ ! -e "$helper" ]]
cp -- "$probe/candidate.py" "$target"
cp -- "$probe/candidate.py" arm/attention_prefill_packed.py
cp -- "$probe/packed_index_fusion.py" "$helper"
(
    cd -- arm
    sha256sum attention_backend.py attention_prefill_packed.py \
        packed-source/deepinfer/ascend_910c/ops/attention_prefill_packed.py \
        packed-source/packed_index_fusion.py >packed-overlay.sha256
    sha256sum --check --strict --quiet packed-overlay.sha256
)
launcher=arm/run_yoco140_alltoall_any8_index_fused.sh
python3 -B - "$control/arm/run_yoco140_alltoall_any8.sh" "$launcher" >launch-change.json <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

source, output = map(Path, sys.argv[1:])
control = source.read_bytes()
anchor = b"    -e DEEPINFER_TASK18_PACKED_PREFILL=1\n"
added = b"    -e DEEPINFER_TASK18_PACKED_INDEX_FUSED=1\n"
if control.count(anchor) != 1 or added in control:
    raise ValueError("The packed mount environment changed")
for expected in (b"DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=8", b"--max-num-batched-tokens 8192"):
    if control.count(expected) != 1:
        raise ValueError(f"Missing qualified serving option: {expected!r}")
candidate = control.replace(anchor, anchor + added)
with output.open("xb") as stream:
    stream.write(candidate)
print(json.dumps({
    "control_launcher_sha256": sha256(control).hexdigest(),
    "candidate_launcher_sha256": sha256(candidate).hexdigest(),
    "engine_change": "Enable the device-qualified packed index fusion; all other serving options match.",
}, indent=2))
PY
bash -n "$launcher"

printf 'waiting-for-xllm-seeded-pair-terminal\n' >pacing.phase
pid=$(cat "$predecessor/pair.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$predecessor/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$predecessor/pair.exit") == 0 ]] || exit 77

export TASK18_DEEPINFER_TASK_ROOT="$deepinfer" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/arm"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=131072
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=131072
export TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'starting-primary-cold128-packed-index-fusion\n' >pacing.phase
bash "$launcher" "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$deepinfer/deepinfer-pr285/single-run."* ]]
grep -Fq 'max_num_batched_tokens=8192' "$run/engine.log"
cmp -- "$previous/fixed-answer-131072.json" "$run/fixed-answer-131072.json"
test -s "$run/physical-ca-compile-seed.json"
test -n "$(find "$run/triton" -type f -name '*_pack_pages*.npubin' -print -quit)"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$receipt_tools" \
    --reference-tools "$deepinfer/aisbench-tools" --profiles 131072 >candidate-native-cold128.json.next
mv -f -- candidate-native-cold128.json.next candidate-native-cold128.json
printf 'primary-cold128-packed-index-fusion-formal-and-quality-verified\n' >pacing.phase
