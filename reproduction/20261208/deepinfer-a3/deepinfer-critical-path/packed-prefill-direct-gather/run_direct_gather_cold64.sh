#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
probe=$(realpath -e -- "$3")
pair=$(realpath -e -- "$4")
model=$(realpath -e -- "$5")
pool=$(realpath -e -- "$6")
legacy=$(realpath -e -- "$7")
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

[[ $(cat "$control/pacing.exit") == 0 && $(cat "$probe/probe.exit") == 0 &&
   $(cat "$pair/pair.exit") == 0 ]]
[[ -z $(docker ps --filter "label=task18.run=${probe##*/}" --format '{{.Names}}') ]]
python3 -B - "$probe/probe-receipt.json" <<'PY'
import json,sys
from pathlib import Path
rows=[json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines()]
assert [r["rows"] for r in rows]==[515,2048]
assert all(r["exact_pages"] and r["bitwise_output_and_lse"] and r["stream_ms"][1]<r["stream_ms"][0] for r in rows)
PY
before=$(realpath -e -- "$(cat "$control/arm/active-run.path")")
root=${before%/deepinfer-pr285/*}
[[ "$before" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' \
    "43943a8b6f8efad9d54d7fdb257d3166f82947de6b0ce22ddf5d8433d328e714  $control/arm/launch.sh" \
    "6b95784631f03f8b355d83430fd98edb85886c2d05089960688b8d0272839f35  $control/arm/model-overlay.json" \
    "c7f9e280caafb515e490c1aea00466fa283f53043c7f0f638775f51a6f903ad3  $control/native-cold64.json" \
    "d38eb99edd148204a42cf575188ba9b0faddcb64c18d1798fb87993ef4b9ebc8  $before/aisbench/formal_65536_validated.json" \
    "3c43d64eae6160bacdcb9ae741832b9861d826da48b2c893eb659c08531dd313  $before/fixed-answer-65536.json" \
    "d04bc924501e79d3ef833396a97d1ba1fac1abc0e9fbc718f2b836c6d68742db  $pair/bundle/SHA256SUMS" |
    sha256sum --check --strict --quiet
(cd "$pair/bundle" && sha256sum --check --strict --quiet SHA256SUMS)
(cd "$control/arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
(cd "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd "$root" && sha256sum --check --strict --quiet peer-inputs.sha256)

printf '%s\n' staging-cold64-packed-direct-gather >pacing.phase
mkdir arm
cp -p -- "$control"/arm/{attention_backend.py,attention_prefill_packed.py,launch.sh,model-overlay.json,moe_candidate.py,packed-overlay.sha256,probe_deepinfer_head32_quality.py,run_xllm_aisbench.py} arm/
cp -p -- "$pair/arm-1/seed_physical_ca.py" arm/
cp -a --reflink=auto -- "$control/arm/packed-source" arm/
python3 -B stage_direct_gather_cold64.py arm "$probe" >direct-gather-change.json
(cd arm && sha256sum --check --strict --quiet packed-overlay.sha256)

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$before" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=65536
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$job/arm" TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0
export TASK18_DEEPINFER_RETRY_PROFILES=65536 TASK18_DEEPINFER_PHASE_SECONDS=1800 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_VOTE_BUNDLE="$pair/bundle" TASK18_DEEPINFER_VOTE_MINIMUM=0 TASK18_DEEPINFER_SLOT_VOTE=1
unset TASK18_DEEPINFER_SEED_RUN
printf '%s\n' starting-cold64-packed-direct-gather >pacing.phase
bash arm/launch.sh "$model" "$pool" formal >candidate.log 2>&1
run=$(realpath -e -- "$(cat arm/active-run.path)")
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
cmp -- "$before/fixed-answer-65536.json" "$run/fixed-answer-65536.json"
cmp -- arm/packed-overlay.sha256 "$run/packed-overlay.sha256"
test -n "$(find "$run/triton" -type f -name '*_pack_pages_direct*.npubin' -print -quit)"
python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$job" \
    --reference-tools "$root/aisbench-tools" --profiles 65536 >native-cold64.json.next
mv -f -- native-cold64.json.next native-cold64.json
printf '%s\n' cold64-packed-direct-gather-qualified >pacing.phase
