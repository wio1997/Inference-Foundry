#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
root=$(realpath -- "$2")
reference=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
interval=${7:-8}
case "$interval" in
    8)
        previous_interval=4
        base="$reference/arm-8192"
        qualified="$reference/arm-8192-sqlite.json"
        expected_launcher=bbbc6821f360be61c7dc4dd4f2cf0a998f605aa9062d836b8045a00e7d404853
        expected_receipt=ec785a082d1fd99f9f04bb15eb2d1399fd3a023ec351c94577b0fd2a9494422f
        manifest_root="$reference"
        [[ $(cat "$reference/pair.exit") == 0 ]]
        ;;
    12|16|compact-mc2|runc8)
        previous_interval=8
        base="$reference/arm"
        qualified="$reference/cold32-any8-sqlite.json"
        expected_launcher=efa10b9fbb35c767783b6d2cc6748cda4f879dbaa5dce98de2c606ecca3dee79
        expected_receipt=eb4bf90f836bb38009858b19fa8e277f3a8a1997e8f87d5047eef43f3b630811
        manifest_root=$(realpath -- "${8:?The accepted overlay manifest root is required}")
        [[ $(cat "$reference/candidate.exit") == 0 && $(cat "$manifest_root/pair.exit") == 0 ]]
        ;;
    *) exit 64 ;;
esac
cd -- "$job"
exec {guard}>candidate.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >candidate.exit.next
    mv -f -- candidate.exit.next candidate.exit
}
trap finish EXIT
trap 'exit 143' TERM

previous=$(realpath -- "$(cat "$base/active-run.path")")
[[ "$previous" == "$root"/deepinfer-pr285/single-run.* ]]
[[ -z $(docker ps -aq --filter "name=task18-deepinfer285-${previous##*.}") ]]
printf '%s\n' \
    "$expected_launcher  $base/launch.sh" \
    "$expected_receipt  $qualified" \
    "5df3f346f520f91876033daa4115d2b5c8e02297bb7fb4e97063a0d38632a63f  $previous/aisbench/measurement_scope.json" |
    tee reference.sha256 | sha256sum --check --strict
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd -- "$base" && sha256sum --check --strict --quiet "$manifest_root/overlay-files.sha256")
(cd -- "$base/packed-source" && sha256sum --check --strict --quiet "$manifest_root/packed-source.sha256")
sha256sum --check --strict upload.sha256

if [[ "$interval" == compact-mc2 ]]; then
    predecessor=$(realpath -e -- "${9:?Expected the active same-node SGLang pair}")
    printf 'waiting-for-sglang-cold32-pair\n' >candidate.phase
    if [[ ! -s "$predecessor/pair.exit" ]]; then
        pid=$(cat "$predecessor/pair.pid")
        deadline=$((SECONDS + 10800))
        until [[ -s "$predecessor/pair.exit" ]]; do
            kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/pair.exit" ]] || exit 76
            ((SECONDS < deadline)) || exit 75
            sleep 30
        done
    fi
    [[ $(cat "$predecessor/pair.exit") == 0 ]]
fi

mkdir arm
while read -r _ file; do
    cp -p -- "$base/$file" arm/
done <"$manifest_root/overlay-files.sha256"
cp -a --reflink=auto -- "$base/packed-source" arm/
cp -p -- "$base/seed_deepinfer_triton_cache.py" arm/
(cd -- arm && sha256sum --check --strict --quiet "$manifest_root/overlay-files.sha256")
(cd -- arm/packed-source && sha256sum --check --strict --quiet "$manifest_root/packed-source.sha256")
if [[ "$interval" == runc8 ]]; then
    [[ ${TASK18_DEEPINFER_TRIAL_RUNC_BINDS:-0} == 1 ]]
    cp -p -- "$base/launch.sh" arm/
    label=cold32-any8-runc
elif [[ "$interval" == compact-mc2 ]]; then
    cp -p -- "$base/launch.sh" arm/
    mv -- arm/moe_candidate.py arm/moe_alltoall_control.py
    python3 -B prepare_deepinfer_compact_mc2.py arm/moe_alltoall_control.py arm/moe_candidate.py
    sha256sum arm/moe_candidate.py >compact-mc2-overlay.sha256
    label=cold32-compact-mc2
else
python3 -B - "$base/launch.sh" "$previous_interval" "$interval" <<'PY' >launcher-contrast.json
from hashlib import sha256
import json
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_bytes()
previous, candidate = map(int, sys.argv[2:])
key = "DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL"
old = f"export {key}={previous}".encode()
new = f"export {key}={candidate}".encode()
assert source.count(old) == 1 and new not in source
assert source.count(b"--max-num-batched-tokens 8192") == 1
updated = source.replace(old, new)
Path("arm/launch.sh").write_bytes(updated)
print(json.dumps({"reference_sha256": sha256(source).hexdigest(),
                  "candidate_sha256": sha256(updated).hexdigest(),
                  "only_option": [key, previous, candidate]}, indent=2))
PY
    label="cold32-any$interval"
fi
if [[ ${TASK18_DEEPINFER_TRIAL_RUNC_BINDS:-0} == 1 ]]; then
    [[ "$interval" == 12 || "$interval" == runc8 ]]
    python3 -B rebind_deepinfer_npu_devices.py arm/launch.sh >device-binding-contrast.json
fi
bash -n arm/launch.sh

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$root/deepinfer-pr285/single-run.BBogNF"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=32768
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=1200 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_SEED_RUN="$previous" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm"
printf 'running-%s-prefill8192\n' "$label" >candidate.phase
bash arm/launch.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -- "$(cat arm/active-run.path)")
[[ "$run" == "$root"/deepinfer-pr285/single-run.* ]]
cmp "$previous/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
if [[ "$interval" == compact-mc2 ]]; then
    grep -F TASK18_COMPACT_MC2 "$run/engine.log" >compact-mc2-activation.log
fi
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$job" \
    --reference-tools "$root/aisbench-tools" --profiles 32768 >"$label-sqlite.json"
printf '%s-formal-and-quality-verified\n' "$label" >candidate.phase
