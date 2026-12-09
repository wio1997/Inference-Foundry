#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
pair=$(realpath -e -- "$2")
prior=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
cd "$job"
exec {guard}>pacing.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pacing.exit.next
    mv -f -- pacing.exit.next pacing.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$pair/pair.exit") == 0 ]]
control="$pair/arm-1"
original=$(realpath -e -- "$(cat "$control/active-run.path")")
root=${original%/deepinfer-pr285/*}
[[ "$original" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' \
    "43943a8b6f8efad9d54d7fdb257d3166f82947de6b0ce22ddf5d8433d328e714  $control/launch.sh" \
    "6b95784631f03f8b355d83430fd98edb85886c2d05089960688b8d0272839f35  $control/model-overlay.json" \
    "f9884f0ad5f717fc803426adbdd1f168f98e34c6a88b84741202526ca2a90efb  $control/moe_candidate.py" \
    "d04bc924501e79d3ef833396a97d1ba1fac1abc0e9fbc718f2b836c6d68742db  $pair/bundle/SHA256SUMS" \
    "a0695d94dd434943b8773bd15c61553f44b69671fe3ad68f8aa6e6f12c3dd404  $pair/arm-1-sqlite.json" \
    "d0fd9f86d9fd92d87e39dbe18951007a44e3241b54248a999e55fd2220223232  $original/aisbench/formal_65536_validated.json" \
    "3c43d64eae6160bacdcb9ae741832b9861d826da48b2c893eb659c08531dd313  $original/fixed-answer-65536.json" |
    sha256sum --check --strict --quiet
(cd "$pair/bundle" && sha256sum --check --strict --quiet SHA256SUMS)
(cd "$control" && sha256sum --check --strict --quiet packed-overlay.sha256)
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd "$root" && sha256sum --check --strict --quiet peer-inputs.sha256)

printf '%s\n' staging-cold64-packed-128-rows >pacing.phase
mkdir arm
cp -p -- "$control"/{attention_backend.py,attention_prefill_packed.py,launch.sh,model-overlay.json,moe_candidate.py,packed-overlay.sha256,probe_deepinfer_head32_quality.py,run_xllm_aisbench.py,seed_physical_ca.py} arm/
cp -a --reflink=auto -- "$control/packed-source" arm/
python3 -B prepare_current_cold64_geometry.py arm >geometry-change.json
(cd arm && sha256sum --check --strict --quiet packed-overlay.sha256)

printf '%s\n' waiting-for-decode-probe-release >pacing.phase
pid=$(cat "$prior/queue.pid")
deadline=$((SECONDS + 7200))
until [[ -s "$prior/queue.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$prior/queue.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
status=$(cat "$prior/queue.exit")
[[ "$status" == 0 || "$status" == 124 ]]
[[ -z $(docker ps --filter "label=task18.run=task18-deepinfer-w8-decode-${prior##*.}" --format '{{.Names}}') ]]
python3 -B - "$prior/probe.jsonl" <<'PY'
import json,re,sys
from pathlib import Path
raw=Path(sys.argv[1]).read_text(errors="replace")
ranks=set()
for match in re.finditer(r'\{"rank":',raw):
    try:
        record,_=json.JSONDecoder().raw_decode(raw[match.start():])
    except ValueError:
        continue
    if record.get("context_released"):
        ranks.add(record["rank"])
assert ranks==set(range(16))
PY

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$original" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=65536
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm" TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0
export TASK18_DEEPINFER_RETRY_PROFILES=65536 TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_VOTE_BUNDLE="$pair/bundle" TASK18_DEEPINFER_VOTE_MINIMUM=0 TASK18_DEEPINFER_SLOT_VOTE=1
unset TASK18_DEEPINFER_SEED_RUN
printf '%s\n' starting-cold64-packed-128-rows >pacing.phase
bash arm/launch.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
cmp -- "$original/fixed-answer-65536.json" "$run/fixed-answer-65536.json"
cmp -- arm/packed-overlay.sha256 "$run/packed-overlay.sha256"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$job" \
    --reference-tools "$root/aisbench-tools" --profiles 65536 >native-cold64.json.next
mv -f -- native-cold64.json.next native-cold64.json
printf '%s\n' cold64-packed-128-rows-qualified >pacing.phase
