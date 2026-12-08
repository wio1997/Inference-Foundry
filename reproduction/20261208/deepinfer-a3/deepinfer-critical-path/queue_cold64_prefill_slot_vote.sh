#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
predecessor=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
reference_tools=$(realpath -e -- "$7")
audit=$(realpath -e -- "$8")
packed_manifest=$(realpath -e -- "$9")
source_bundle=${10}
cd -- "$job"
exec {guard}>pair.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict upload.sha256
[[ $(cat "$control/pair.exit") == 0 ]]
source_arm="$control/arm-0"
previous=$(realpath -e -- "$(cat "$source_arm/active-run.path")")
root=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
launch="$source_arm/launch.sh"
engine_sha=c399830e166b837429d56d0f76cb6b4831bb8ec37205f0d19d8a98113e22b7b3
bundle_sha=d04bc924501e79d3ef833396a97d1ba1fac1abc0e9fbc718f2b836c6d68742db
printf '%s\n' \
    "78a26aa522baf72fa3a8d616fd3b745937f085eedcea2bb5f3c8ebb68ef38f98  $job/known_hosts" \
    "eeb23c2fefcf358fc3d138cc309d54bc22cf885c665264d2483ecbceae4e77a3  $launch" \
    "fe048d56b6fcdef50944ed9d5c0f8279b1b6bb30ded5aa91ac342c8f8fb32c1b  $control/arm-0-sqlite.json" \
    "3c43d64eae6160bacdcb9ae741832b9861d826da48b2c893eb659c08531dd313  $previous/fixed-answer-65536.json" \
    "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285  $source_arm/packed-overlay.sha256" \
    "834e386899cfa77cfbc54c0175281c09adea577b66f89677972e60f0d92e0e08  $packed_manifest" |
    sha256sum --check --strict
(cd -- "$source_arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
(cd -- "$source_arm/packed-source" && sha256sum --check --strict --quiet "$packed_manifest")
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

for slot in 1 0; do
    arm="$job/arm-$slot"
    mkdir -- "$arm"
    for rel in packed-overlay.sha256 model-overlay.json seed_physical_ca.py \
        probe_deepinfer_head32_quality.py run_xllm_aisbench.py moe_candidate.py; do
        cp -p -- "$source_arm/$rel" "$arm/$rel"
    done
    while read -r _ rel; do cp -p -- "$source_arm/$rel" "$arm/$rel"; done <"$source_arm/packed-overlay.sha256"
    cp -a --reflink=auto -- "$source_arm/packed-source" "$arm/"
    (cd -- "$arm/packed-source" && sha256sum --check --strict --quiet "$packed_manifest")
    (cd -- "$arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
    python3 -B - "$launch" "$arm/launch.sh" <<'PY'
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
body = source.read_text()
mount = 'vote_mount=(-e "DEEPINFER_PREFILL_MIN_READY_RANKS=$vote_minimum"'
runtime = 'min_ready=envs.DEEPINFER_PREFILL_MIN_READY_RANKS, any='
assert body.count(mount) == body.count(runtime) == 1
body = body.replace(mount, mount + '\n  -e "DEEPINFER_PREFILL_VOTE_REQUIRES_FREE_SLOT=$TASK18_DEEPINFER_SLOT_VOTE"')
body = body.replace(runtime, 'min_ready=envs.DEEPINFER_PREFILL_MIN_READY_RANKS, '
                    'slot_vote=envs.DEEPINFER_PREFILL_VOTE_REQUIRES_FREE_SLOT, any=')
destination.write_text(body)
PY
    bash -n "$arm/launch.sh"
done
cmp -- arm-1/launch.sh arm-0/launch.sh
sha256sum arm-1/launch.sh >pair-launcher.sha256

printf 'waiting-for-primary-xllm-cold32-budget-pair\n' >pair.phase
pid=$(cat "$predecessor/pair.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$predecessor/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$predecessor/pair.exit") == 0 ]] || exit 77

printf 'receiving-slot-vote-native-extension\n' >pair.phase
bundle="$job/bundle"
mkdir -- "$bundle"
peer=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -o "UserKnownHostsFile=$job/known_hosts")
printf -v rsh '%q ' "${peer[@]}"
ionice -c 3 nice -n 15 rsync -a --partial --bwlimit=20M -e "$rsh" "$source_bundle/" "$bundle/"
printf '%s\n' "$bundle_sha  $bundle/SHA256SUMS" | sha256sum --check --strict
(cd -- "$bundle" && sha256sum --check --strict SHA256SUMS)
[[ $(cat "$bundle/build.exit") == 0 ]]

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=65536
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=65536
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_VOTE_BUNDLE="$bundle" TASK18_DEEPINFER_VOTE_MINIMUM=0
unset TASK18_DEEPINFER_SEED_RUN

for slot in 1 0; do
    arm="$job/arm-$slot"
    printf 'running-primary-cold64-any8-slot-vote-%s\n' "$slot" >pair.phase
    TASK18_DEEPINFER_PACKED_PREFILL_DIR="$arm" TASK18_DEEPINFER_SLOT_VOTE="$slot" \
        bash "$arm/launch.sh" "$model" "$pool" formal >"arm-$slot.log" 2>&1
    run=$(realpath -e -- "$(cat "$arm/active-run.path")")
    [[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
    cmp -- "$previous/fixed-answer-65536.json" "$run/fixed-answer-65536.json"
    python3 -B - "$run/prefill-vote-runtime.json" "$slot" "$engine_sha" <<'PY'
import json
from pathlib import Path
import sys

runtime, slot, engine = sys.argv[1:]
receipt = json.loads(Path(runtime).read_bytes())
assert receipt == dict(sha256=engine, min_ready=0, slot_vote=bool(int(slot)), any=8, regular=70)
PY
    cp -p -- "$run/prefill-vote-runtime.json" "arm-$slot-runtime.json"
    python3 -B "$audit" "$run" --engine deepinfer --receipt-tools "$reference_tools" \
        --reference-tools "$root/aisbench-tools" --profiles 65536 >"arm-$slot-sqlite.json.next"
    mv -- "arm-$slot-sqlite.json.next" "arm-$slot-sqlite.json"
done
printf 'primary-cold64-both-slot-vote-arms-qualified\n' >pair.phase
