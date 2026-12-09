#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
vote_trial=$(realpath -e -- "$3")
preceding=$(realpath -e -- "$4")
packed_manifest=$(realpath -e -- "$5")
model=$(realpath -e -- "$6")
pool=$(realpath -e -- "$7")
legacy=$(realpath -e -- "$8")
receipt_tools=$(realpath -e -- "$9")
cd -- "$job"
exec {guard}>pair.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict upload.sha256
[[ $(cat "$control/pacing.exit") == 0 && $(cat "$vote_trial/pair.exit") == 0 ]]
source_arm="$control/arm"
previous=$(realpath -e -- "$(cat "$source_arm/active-run.path")")
root=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
bundle="$vote_trial/bundle"
stock="$source_arm/run_yoco140_alltoall_any4.sh"
vote="$vote_trial/arm-1/launch.sh"
engine_sha=c399830e166b837429d56d0f76cb6b4831bb8ec37205f0d19d8a98113e22b7b3
printf '%s\n' \
    "3a5dab1affbd35fcf09d2c490525905a737d3fb1ef0ff6efd531f94e73dea5b4  $stock" \
    "43943a8b6f8efad9d54d7fdb257d3166f82947de6b0ce22ddf5d8433d328e714  $vote" \
    "d04bc924501e79d3ef833396a97d1ba1fac1abc0e9fbc718f2b836c6d68742db  $bundle/SHA256SUMS" \
    "642fc3c9fddc9da883a84eaa747707009101105736c13f033742d57b20a7b836  $previous/aisbench/formal_32768_validated.json" \
    "3ea9e948ee0ef2e9e90e20c3e7c17b93d4bf0e842922b7285b0e102d2a6b6087  $previous/fixed-answer-32768.json" \
    "c1c54944052b76b2c3086ff33f641ba2c5bfba07e751a61346c124b4783d648a  $control/candidate-native-cold32.json" \
    "857451047ade93de09917dbc6d98a70df12732ac4575d5eea5a522649db1ea1e  $control/pacing-inputs.sha256" \
    "834e386899cfa77cfbc54c0175281c09adea577b66f89677972e60f0d92e0e08  $packed_manifest" |
    sha256sum --check --strict
(cd -- "$bundle" && sha256sum --check --quiet --strict SHA256SUMS)
(cd -- "$control" && sha256sum --check --strict --quiet pacing-inputs.sha256)
(cd -- "$source_arm/packed-source" && sha256sum --check --strict --quiet "$packed_manifest")
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

python3 -B - "$stock" "$vote" cold32-launch.sh >launcher-validation.json <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
stock, extended, output = map(Path, sys.argv[1:])
before, source = stock.read_bytes(), extended.read_bytes()
old, new = b"    export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=8\n", b"    export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=4\n"
if source.count(old) != 1:
    raise ValueError("The measured slot-vote launch changed")
candidate = source.replace(old, new)
block_start = candidate.index(b"vote_bundle=$(realpath")
block_end = candidate.index(b"prefill_overlay=", block_start)
stripped = candidate[:block_start] + candidate[block_end:]
mount = b' "${vote_mount[@]}"'
record = [line for line in stripped.splitlines(keepends=True) if b"/run-task/prefill-vote-runtime.json" in line]
if stripped.count(mount) != 1 or len(record) != 1:
    raise ValueError("Expected vote mount and actual native receipt")
stripped = stripped.replace(mount, b"").replace(record[0], b"")
if stripped != before:
    raise ValueError("Expected identical cold32K options except for the vote extension")
output.write_bytes(candidate)
print(json.dumps({
    "reference_launch_sha256": sha256(before).hexdigest(),
    "candidate_launch_sha256": sha256(candidate).hexdigest(),
    "prefill_any_interval": 4,
    "only_measured_arm_difference": "Native free-slot vote gate.",
}, indent=2))
PY
bash -n cold32-launch.sh
for slot in 1 0; do
    arm="arm-$slot"
    mkdir -- "$arm"
    for rel in packed-overlay.sha256 model-overlay.json seed_physical_ca.py \
        probe_deepinfer_head32_quality.py run_xllm_aisbench.py moe_candidate.py; do
        cp -p -- "$source_arm/$rel" "$arm/$rel"
    done
    while read -r _ rel; do cp -p -- "$source_arm/$rel" "$arm/$rel"; done <"$source_arm/packed-overlay.sha256"
    cp -a --reflink=auto -- "$source_arm/packed-source" "$arm/"
    (cd -- "$arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
    (cd -- "$arm/packed-source" && sha256sum --check --strict --quiet "$packed_manifest")
    cp -- cold32-launch.sh "$arm/launch.sh"
done

printf 'waiting-for-deepinfer-cold128-diagnostic\n' >pair.phase
pid=$(cat "$preceding/trace.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/trace.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/trace.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trace.exit") == 0 ]] || exit 77

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=32768
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=32768
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_VOTE_BUNDLE="$bundle" TASK18_DEEPINFER_VOTE_MINIMUM=0
unset TASK18_DEEPINFER_SEED_RUN

for slot in 1 0; do
    arm="$job/arm-$slot"
    printf 'running-primary-cold32-any4-slot-vote-%s\n' "$slot" >pair.phase
    TASK18_DEEPINFER_PACKED_PREFILL_DIR="$arm" TASK18_DEEPINFER_SLOT_VOTE="$slot" \
        bash "$arm/launch.sh" "$model" "$pool" formal >"arm-$slot.log" 2>&1
    run=$(realpath -e -- "$(cat "$arm/active-run.path")")
    [[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
    cmp -- "$previous/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
    python3 -B - "$run/prefill-vote-runtime.json" "$slot" "$engine_sha" <<'PY'
import json
from pathlib import Path
import sys
file, slot, engine = sys.argv[1:]
v = json.loads(Path(file).read_bytes())
assert v == dict(sha256=engine, min_ready=0, slot_vote=bool(int(slot)), any=4, regular=70)
PY
    cp -p -- "$run/prefill-vote-runtime.json" "arm-$slot-runtime.json"
    python3 -B "$control/audit_native_four_tier_receipts.py" "$run" --engine deepinfer \
        --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" \
        --profiles 32768 >"arm-$slot-sqlite.json.next"
    mv -f -- "arm-$slot-sqlite.json.next" "arm-$slot-sqlite.json"
done
printf 'primary-cold32-both-slot-vote-arms-qualified\n' >pair.phase
