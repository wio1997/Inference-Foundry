#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
predecessor=$(realpath -e -- "$3")
root=$(realpath -e -- "$4")
model=$(realpath -e -- "$5")
pool=$(realpath -e -- "$6")
legacy=$(realpath -e -- "$7")
reference_tools=$(realpath -e -- "$8")
packed_manifest=$(realpath -e -- "$9")
source_bundle=${10}
handoff=${11:-normal}
[[ "$handoff" == normal || "$handoff" == profile-stop-timeout ]]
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
[[ $(cat "$control/pacing.exit") == 0 ]]
source_arm="$control/arm"
previous=$(realpath -e -- "$(cat "$source_arm/active-run.path")")
[[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
launch="$source_arm/run_yoco140_alltoall_any8.sh"
printf '%s\n' \
    "78a26aa522baf72fa3a8d616fd3b745937f085eedcea2bb5f3c8ebb68ef38f98  $job/known_hosts" \
    "e74fbabb875e178052d96047a3169abf740fff8beec6922e59851034854f0482  $control/candidate-native-cold64.json" \
    "139ea8c7595e658c40501b5f3926b4ac7e88d2a19763a20eaca2184bbd904fd6  $previous/aisbench/formal_65536_validated.json" \
    "3c43d64eae6160bacdcb9ae741832b9861d826da48b2c893eb659c08531dd313  $previous/fixed-answer-65536.json" \
    "3048ef61a9bb6bb5f4b5e15edd8d582afbce138e995e085e97e2630834075273  $launch" \
    "6b95784631f03f8b355d83430fd98edb85886c2d05089960688b8d0272839f35  $source_arm/model-overlay.json" \
    "bb0bc267da8d264553a718b94668f5f0373a93c2e58018b6aa78adefe9489541  $source_arm/seed_physical_ca.py" \
    "f9884f0ad5f717fc803426adbdd1f168f98e34c6a88b84741202526ca2a90efb  $source_arm/moe_candidate.py" \
    "073fb15f8b98846ea290d7afcb93818f986ef9302c5d71442c75aef55edb7285  $source_arm/packed-overlay.sha256" \
    "834e386899cfa77cfbc54c0175281c09adea577b66f89677972e60f0d92e0e08  $packed_manifest" |
    tee reference.sha256 | sha256sum --check --strict
(cd -- "$source_arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
(cd -- "$source_arm/packed-source" && sha256sum --check --strict --quiet "$packed_manifest")
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

model_files=(packed-overlay.sha256 model-overlay.json seed_physical_ca.py probe_deepinfer_head32_quality.py run_xllm_aisbench.py moe_candidate.py)
for rel in "${model_files[@]}"; do test -f "$source_arm/$rel"; done
for minimum in 3 0; do
    arm="$job/arm-$minimum"
    mkdir -- "$arm"
    while read -r _ rel; do cp -p -- "$source_arm/$rel" "$arm/$rel"; done <"$source_arm/packed-overlay.sha256"
    for rel in "${model_files[@]}"; do
        cp -p -- "$source_arm/$rel" "$arm/$rel"
        cmp -- "$source_arm/$rel" "$arm/$rel"
    done
    cp -a --reflink=auto -- "$source_arm/packed-source" "$arm/"
    (cd -- "$arm/packed-source" && sha256sum --check --strict --quiet "$packed_manifest")
    (cd -- "$arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
    for rel in config.py environ.py _so/ascend-910c-cann9.2-aarch64/_C.cpython-312-aarch64-linux-gnu.so model_executor/models/v4_modules/mlp.py; do
        test -f "$arm/packed-source/deepinfer/$rel"
    done
    python3 -B - "$launch" "$arm/launch.sh" <<'PY'
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
setup = '''vote_bundle=$(realpath -e -- "$TASK18_DEEPINFER_VOTE_BUNDLE")
vote_minimum=$TASK18_DEEPINFER_VOTE_MINIMUM
[[ "$vote_minimum" == 3 || "$vote_minimum" == 0 ]]
native=_so/ascend-910c-cann9.2-aarch64/_C.cpython-312-aarch64-linux-gnu.so
vote_mount=(-e "DEEPINFER_PREFILL_MIN_READY_RANKS=$vote_minimum"
  -v "$vote_bundle/_C.cpython-312-aarch64-linux-gnu.so:/deepinfer-source/deepinfer/$native:ro"
  -v "$vote_bundle/config.py:/deepinfer-source/deepinfer/config.py:ro"
  -v "$vote_bundle/environ.py:/deepinfer-source/deepinfer/environ.py:ro")
'''
mounts = '"${prefill_mount[@]}" "${packed_mount[@]}" "${forward_mount[@]}" "${yoco_env[@]}"'
entrypoint = '    exec python3 -u /benchmark-adapter/'
witness = '''    python3 -c "import hashlib, json; from pathlib import Path; import torch; from deepinfer import _C, envs; p=Path(_C.__file__); print(json.dumps(dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), min_ready=envs.DEEPINFER_PREFILL_MIN_READY_RANKS, any=envs.DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL, regular=envs.DEEPINFER_PREFILL_ATTEMPT_INTERVAL)))" >/run-task/prefill-vote-runtime.json
'''
body = source.read_text()
for anchor, edit in (("\nprefill_overlay=", "\n" + setup + "\nprefill_overlay="),
                     (mounts, mounts + ' "${vote_mount[@]}"'),
                     (entrypoint, witness + entrypoint)):
    assert body.count(anchor) == 1, anchor
    body = body.replace(anchor, edit)
destination.write_text(body)
PY
    bash -n "$arm/launch.sh"
done
cmp -- arm-3/launch.sh arm-0/launch.sh

printf 'waiting-for-primary-xllm-first-wave-profile-terminal\n' >pair.phase
pid=$(cat "$predecessor/profile.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$predecessor/profile.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/profile.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
previous_exit=$(cat "$predecessor/profile.exit")
if [[ "$handoff" == profile-stop-timeout ]]; then
    [[ "$previous_exit" == 1 ]] || exit 77
    ! kill -0 "$pid" 2>/dev/null || exit 77
    grep -Fq 'socket.timeout: timed out' "$predecessor/profile-runner.log" || exit 77
    profile_stage=$(realpath -e -- "$(cat "$predecessor/cold32-profile-stage.path")")
    profile_run=$(realpath -e -- "$(cat "$profile_stage/run.path")")
    profile_container="task18-xllm-${profile_run##*/}"
    [[ $(docker inspect --format '{{.State.Running}}' "$profile_container" 2>/dev/null || true) != true ]] || exit 77
    python3 -B - "$profile_run/cold32-prefill-profile-capture.json" <<'PY'
import json
from pathlib import Path
import sys

capture = json.loads(Path(sys.argv[1]).read_bytes())
assert capture['start_http_status'] == 200 and len(capture['samples']) == 16
assert 'stop_http_status' not in capture and not capture.get('capture_succeeded', False)
PY
else
    [[ "$previous_exit" == 0 ]] || exit 77
fi

printf 'receiving-verified-deepinfer-native-overlay\n' >pair.phase
bundle="$job/bundle"
mkdir -- "$bundle"
peer=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -o "UserKnownHostsFile=$job/known_hosts")
printf -v rsh '%q ' "${peer[@]}"
ionice -c 3 nice -n 15 rsync -a --partial --bwlimit=20M -e "$rsh" "$source_bundle/" "$bundle/"
printf '%s\n' "450a0d1b13c776e07712fdea7fb48156bfb42d63e487b99d17cfdb02ceb76500  $bundle/SHA256SUMS" | sha256sum --check --strict
(cd -- "$bundle" && sha256sum --check --strict SHA256SUMS)
[[ $(cat "$bundle/build.exit") == 0 ]]


export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$previous" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=65536
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=65536
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_VOTE_BUNDLE="$bundle"
unset TASK18_DEEPINFER_SEED_RUN

for minimum in 3 0; do
    arm="$job/arm-$minimum"
    printf 'running-primary-cold64-any8-min-ready-%s\n' "$minimum" >pair.phase
    TASK18_DEEPINFER_PACKED_PREFILL_DIR="$arm" TASK18_DEEPINFER_VOTE_MINIMUM="$minimum" \
        bash "$arm/launch.sh" "$model" "$pool" formal >"arm-$minimum.log" 2>&1
    run=$(realpath -e -- "$(cat "$arm/active-run.path")")
    [[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
    cmp -- "$previous/fixed-answer-65536.json" "$run/fixed-answer-65536.json"
    python3 -B - "$run/prefill-vote-runtime.json" "$minimum" <<'PY'
import json
from pathlib import Path
import sys

runtime, minimum = Path(sys.argv[1]), int(sys.argv[2])
receipt = json.loads(runtime.read_bytes())
assert receipt['sha256'] == '9cdf9d88c22a118087f3f4674483e6fb89261c1314b4e49f93c7eb64fa5cd644'
assert receipt['min_ready'] == minimum and receipt['any'] == 8 and receipt['regular'] > 0
PY
    cp -p -- "$run/prefill-vote-runtime.json" "arm-$minimum-runtime.json"
    python3 -B "$control/audit_native_four_tier_receipts.py" "$run" --engine deepinfer \
        --receipt-tools "$reference_tools" --reference-tools "$root/aisbench-tools" --profiles 65536 >"arm-$minimum-sqlite.json.next"
    mv -- "arm-$minimum-sqlite.json.next" "arm-$minimum-sqlite.json"
done
printf 'primary-cold64-both-min-ready-rank-arms-qualified\n' >pair.phase
