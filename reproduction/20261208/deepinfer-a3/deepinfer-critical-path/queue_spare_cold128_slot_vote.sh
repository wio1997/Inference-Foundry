#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
bundle_source=$6
site=${7:-spare}
profile=${9:-131072}
slot_flag=${10:-1}
predecessor=${11:-}
prefill_budget=${12:-8192}
case "$prefill_budget:$site:$profile:$slot_flag" in
    8192:*|12288:primary:262144:1) ;;
    *) exit 64 ;;
esac
case "$site:$profile" in
    spare:131072|primary:131072|primary:262144) ;;
    *) exit 64 ;;
esac
case "$site" in
    spare)
        slots=(1 0)
        previous_receipt=cold128-any8-sqlite.json
        base_launch=run_cold128_any8.sh
        previous_exit=candidate.exit
        launcher_sha=833cd547cde34ce811ac9245955f1d8e104b1904dab2632dd777500b0088df88
        receipt_sha=cb7801e4d262d269b00924c835037df7416b7975b852975f12675e4e30c177fd
        fixed_sha=759b6890e6d3ef50ddadd0268c08742790d22345257f8c263f5942482eaeace4
        receipt_tools=$control
        ;;
    primary)
        case "$profile:$slot_flag" in
            131072:1|262144:1|262144:0) slots=("$slot_flag") ;;
            *) exit 64 ;;
        esac
        base_launch=run_yoco140_alltoall_any8.sh
        previous_exit=pacing.exit
        launcher_sha=3048ef61a9bb6bb5f4b5e15edd8d582afbce138e995e085e97e2630834075273
        if [[ "$profile" == 262144 ]]; then
            previous_receipt=candidate-native-cold256.json
            receipt_sha=42014b20cb7ed552198891e3812fa4cdb8e2b62f09d71fb5f65a806b7e0bfe34
            fixed_sha=de95a97ae3dd720967aaa22c0742bfbc99ccaf8433c73fe16df116fd51ea533b
        else
            previous_receipt=candidate-native-cold128.json
            receipt_sha=8688b3b24552e95f622190c123de2293cf299531e9d555f476a64a861a794143
            fixed_sha=3624106837d2630fcb3e0d1a6be7eadd49e82af9b343721f8636385c546f5525
        fi
        receipt_tools=$(realpath -e -- "${8:?Expected the verified SQLite receipt tools directory}")
        ;;
    *) exit 64 ;;
esac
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

printf 'checking-%s-cold%s-control\n' "$site" "$((profile / 1024))" >pair.phase
sha256sum --check --strict upload.sha256
[[ $(cat "$control/$previous_exit") == 0 ]]
original=$(realpath -e -- "$(cat "$control/arm/active-run.path")")
root=${original%/deepinfer-pr285/*}
[[ "$original" == "$root/deepinfer-pr285/single-run."* ]]
engine=c399830e166b837429d56d0f76cb6b4831bb8ec37205f0d19d8a98113e22b7b3
launcher="$control/arm/$base_launch"
printf '%s\n' \
    "$launcher_sha  $launcher" \
    "$receipt_sha  $control/$previous_receipt" \
    "$fixed_sha  $original/fixed-answer-$profile.json" \
    "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285  $control/arm/packed-overlay.sha256" |
    sha256sum --check --strict
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd -- "$control/arm" && sha256sum --check --strict --quiet packed-overlay.sha256)

for flag in "${slots[@]}"; do
    arm="$job/arm-$flag"
    mkdir -- "$arm"
    find "$control/arm" -maxdepth 1 -type f ! -name active-run.path -print0 |
        xargs -0 cp -p -t "$arm" --
    cp -a --reflink=auto -- "$control/arm/packed-source" "$arm/"
    (cd -- "$arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
    python3 -B - "$launcher" "$arm/launch.sh" "$prefill_budget" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

source, dest = map(Path, sys.argv[1:3])
budget = int(sys.argv[3])
body = source.read_text()
mounts = '"${prefill_mount[@]}" "${packed_mount[@]}" "${forward_mount[@]}" "${yoco_env[@]}"'
paths = '''
vote_bundle=$(realpath -e -- "$TASK18_DEEPINFER_VOTE_BUNDLE")
vote_mount=(-e "DEEPINFER_PREFILL_MIN_READY_RANKS=0"
  -e "DEEPINFER_PREFILL_VOTE_REQUIRES_FREE_SLOT=$TASK18_DEEPINFER_SLOT_VOTE"
  -v "$vote_bundle/_C.cpython-312-aarch64-linux-gnu.so:/deepinfer-source/deepinfer/_so/ascend-910c-cann9.2-aarch64/_C.cpython-312-aarch64-linux-gnu.so:ro"
  -v "$vote_bundle/config.py:/deepinfer-source/deepinfer/config.py:ro"
  -v "$vote_bundle/environ.py:/deepinfer-source/deepinfer/environ.py:ro")
'''
runtime_check = '''    python3 -c "import hashlib,json; from pathlib import Path; import torch; from deepinfer import _C,envs; print(json.dumps(dict(sha256=hashlib.sha256(Path(_C.__file__).read_bytes()).hexdigest(),min_ready=envs.DEEPINFER_PREFILL_MIN_READY_RANKS,slot_vote=envs.DEEPINFER_PREFILL_VOTE_REQUIRES_FREE_SLOT,any=envs.DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL,regular=envs.DEEPINFER_PREFILL_ATTEMPT_INTERVAL)))" >/run-task/prefill-vote-runtime.json
'''
for old, new in (("\nprefill_overlay=", paths+"\nprefill_overlay="),
                 (mounts, mounts+' "${vote_mount[@]}"'),
                 ("    exec python3 -u /benchmark-adapter/",runtime_check+"    exec python3 -u /benchmark-adapter/")):
    assert body.count(old)==1
    body=body.replace(old,new)
if budget != 8192:
    pinned_control = "f70fe4c2f189661f3067350304fc15d5021179cc5b5fa1a0887afd529c1a056d"
    old_budget = "--max-num-batched-tokens 8192 "
    if sha256(body.encode()).hexdigest() != pinned_control or body.count(old_budget) != 1:
        raise ValueError("The 12K arm must differ only from the qualified 8K slot-vote launch")
    dest.with_name("prefill-budget-control.sha256").write_text(pinned_control + "\n")
    body = body.replace(old_budget, f"--max-num-batched-tokens {budget} ", 1)
dest.write_text(body)
PY
    bash -n "$arm/launch.sh"
done
if [[ "$site" == spare ]]; then
    cmp -- "$job/arm-0/launch.sh" "$job/arm-1/launch.sh"
fi
sha256sum "$job/arm-${slots[0]}/launch.sh" >launcher.sha256

printf 'receiving-slot-vote-native-extension\n' >pair.phase
bundle="$job/bundle"
mkdir -- "$bundle"
bundle_files=(SHA256SUMS _C.cpython-312-aarch64-linux-gnu.so config.py environ.py native-prefill-slot-vote-probe.json build.exit)
if [[ "$site" == primary ]]; then
    source=$(realpath -e -- "$bundle_source")
    (cd -- "$source" && cp -p -- "${bundle_files[@]}" "$bundle/")
else
    remote_files=()
    for name in "${bundle_files[@]}"; do
        remote_files+=("$bundle_source/$name")
    done
    scp -p -q -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 "${remote_files[@]}" "$bundle/"
fi
printf '%s\n' "d04bc924501e79d3ef833396a97d1ba1fac1abc0e9fbc718f2b836c6d68742db  $bundle/SHA256SUMS" |
    sha256sum --check --strict
(cd -- "$bundle" && sha256sum --check --strict SHA256SUMS)
[[ $(cat "$bundle/build.exit") == 0 ]]

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$original" TASK18_DEEPINFER_VOTE_BUNDLE="$bundle"
if [[ "$site" == primary ]]; then
    export TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE="$profile"
fi
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES="$profile"
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=1200 TASK18_DEEPINFER_PHASE_SECONDS=1800
unset TASK18_DEEPINFER_SEED_RUN

if [[ -n "$predecessor" ]]; then
    predecessor=$(realpath -e -- "$predecessor")
    printf 'waiting-for-xllm-cold32-separate-shared-prefill\n' >pair.phase
    pid=$(cat "$predecessor/repeat.pid")
    deadline=$((SECONDS + 10800))
    until [[ -s "$predecessor/repeat.exit" ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/repeat.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 30
    done
    [[ $(cat "$predecessor/repeat.exit") == 0 ]]
fi

for flag in "${slots[@]}"; do
    arm="$job/arm-$flag"
    printf 'running-%s-cold%s-any8-slot-vote-%s\n' "$site" "$((profile / 1024))" "$flag" >pair.phase
    TASK18_DEEPINFER_PACKED_PREFILL_DIR="$arm" TASK18_DEEPINFER_SLOT_VOTE="$flag" \
        bash "$arm/launch.sh" "$model" "$pool" formal >"arm-$flag.log" 2>&1
    run=$(realpath -e -- "$(cat "$arm/active-run.path")")
    [[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
    if [[ "$prefill_budget" != 8192 ]]; then
        grep -Fq "max_num_batched_tokens=$prefill_budget," "$run/engine.log"
    fi
    if [[ "$site" == spare ]]; then
        cmp -- "$original/fixed-answer-$profile.json" "$run/quality.json"
        cp -- "$run/quality.json" "$run/fixed-answer-$profile.json"
    else
        cmp -- "$original/fixed-answer-$profile.json" "$run/fixed-answer-$profile.json"
    fi
    python3 -B - "$run/prefill-vote-runtime.json" "$flag" "$engine" <<'PY'
import json
from pathlib import Path
import sys

file, flag, engine = sys.argv[1:]
expected = dict(sha256=engine, min_ready=0, slot_vote=bool(int(flag)), any=8, regular=70)
assert json.loads(Path(file).read_bytes()) == expected
PY
    cp -p -- "$run/prefill-vote-runtime.json" "arm-$flag-runtime.json"
    python3 -B "$control/audit_native_four_tier_receipts.py" "$run" --engine deepinfer \
        --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" --profiles "$profile" \
        >"arm-$flag-sqlite.json.next"
    mv -- "arm-$flag-sqlite.json.next" "arm-$flag-sqlite.json"
done
printf '%s-cold%s-slot-vote-qualified\n' "$site" "$((profile / 1024))" >pair.phase
