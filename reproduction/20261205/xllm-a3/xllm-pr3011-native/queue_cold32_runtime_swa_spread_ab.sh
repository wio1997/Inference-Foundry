#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
auditor=$(realpath -e -- "$6")
receipt_tools=$(realpath -e -- "$7")
seed=$(realpath -e -- "$8")
preceding=$(realpath -e -- "$9")
swa=$(realpath -e -- "${10}")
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
[[ $(cat "$reference/repeat.exit") == 0 ]]
ref_run=$(realpath -e -- "$(cat "$reference/repeat-run.path")")
root=$(dirname -- "$ref_run")
[[ "$seed" == "$root"/pr3011-cold32-5p5-cache-seed.* ]]
overlay="$root/cold32-separate-shared-prefill.artW46/deepseek_v41.py"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
base_runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engine_sha=44aabc39a1bf4f79afa3a430baa14e8f018b74cddff004c9b3c3ea55fca3b7b8
printf '%s\n' \
    "$engine_sha  xllm" \
    "f673e8ee49e887d4d4c188fbeff25b21df17ab085b10e84703ca71fd9a43bf08  $swa/prefill_swa.py" \
    "f8d9e5b811c91ceaab8cea37e01f9656b5f967b2a2dd7cde995a691e1bc52f10  $swa/private_swa.py" \
    "88ed1bc840746e3c614630687e1987ecd9303413f395d445480fec920723f16c  $reference/repeat-sqlite.json" \
    "82dc83f8e082a29b0cb705cfadaa899ee0a83ff2e6e5d668b780f2057f7b86fe  $ref_run/fixed-answer-32768.json" \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $base_runner" \
    "76964d1b98b3fa3c8b1431db389297a7f7c9ce841ac535b672c9006198ef5001  $overlay" \
    "9b5a121dd9ec4810a8ed861e101115a6468de4a2ea8a97714076fa55209ef3a2  $(dirname -- "$overlay")/run_xllm_aisbench.py" \
    "35f2c009b0153f0a267fe3569ebd7b4e26d23daa0814cf69565be6a39ffc770e  $seed/triton-seed/seed-manifest.json" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" |
    sha256sum --check --strict
(cd -- "$root" && sha256sum --check --quiet --strict workload.sha256)
(cd -- "$model" && sha256sum --check --quiet --strict "$root/model-controls.sha256")

runner=$(mktemp -p "$root" run-cold32-prefill-rank-spread.XXXXXX.sh)
python3 -B - "$base_runner" "$runner" <<'PY'
from pathlib import Path
import sys

source, target = map(Path, sys.argv[1:])
raw = source.read_text()
anchor = '-e "XLLM_COLOCATED_DECODE_AFTER_PREFILL=$TASK18_XLLM_PR3011_DECODE_OPPORTUNITY")'
if raw.count(anchor) != 1 or 'XLLM_SPREAD_NEW_PREFILLS' in raw:
    raise ValueError('The pinned launcher no longer has the expected environment call')
# The pinned benchmark client must remain selected at the reduced baseline budget.
old_budget = 'kv_cache_budget=6442450944'
old_default_check = 'if [[ "$kv_cache_budget" != 6442450944 ]]; then'
if raw.count(old_budget) != 1 or raw.count(old_default_check) != 1:
    raise ValueError('The pinned launcher no longer has the expected default KV budget')
raw = raw.replace(old_budget, 'kv_cache_budget=5905580032')
raw = raw.replace(old_default_check, 'if [[ "$kv_cache_budget" != 5905580032 ]]; then')
raw = raw.replace(anchor, anchor[:-1] + ' -e "XLLM_SPREAD_NEW_PREFILLS=$TASK18_XLLM_SPREAD_NEW_PREFILLS")')
mount_anchor = 'python_overlays=()\n'
verify_anchor = 'mv -- "$run/models.json.next" "$run/models.json"\n'
if raw.count(mount_anchor) != 1 or raw.count(verify_anchor) != 1:
    raise ValueError('The pinned launcher no longer has its SWA overlay anchors')
mount = """swa_target="$package/xllm_kernel/ops/attention/dsv41/_triton"
swa_overlay="$pr3011_run_stage/runtime_table"
[[ "$runtime_profile" == pr3011 && -n "$pr3011_run_stage" && -d "$swa_overlay" ]]
"""
for name, digest in (
    ('prefill_swa.py', '9dc4fa20de92d49c6e5a0fed4424293b0976570c564d99c449047e4b47f12d13'),
    ('private_swa.py', '322e8d366f641040ff411b2a9d386fda71316deaf3107fa64daef7620a02a25f'),
):
    mount += f'printf "%s  %s\\n" "{digest}" "$swa_target/{name}" | sha256sum --check --quiet\n'
    mount += f'python_overlays+=(-v "$swa_overlay/{name}:$swa_target/{name}:ro")\n'
verify = r"""for module in prefill_swa.py private_swa.py; do
  expected=$(sha256sum "$swa_overlay/$module" | cut -d ' ' -f 1)
  actual=$(docker exec "$name" sha256sum "$swa_target/$module" | cut -d ' ' -f 1)
  [[ "$actual" == "$expected" ]]
  printf '%s  %s\n' "$actual" "$module" >>"$run/swa-runtime-table.sha256"
done
"""
raw = raw.replace(mount_anchor, mount_anchor + mount)
target.write_text(raw.replace(verify_anchor, verify_anchor + verify))
PY
bash -n "$runner"
sha256sum "$runner" >pair-runner.sha256
export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_XLLM_DEVICE_WAIT_SECONDS=2700
export TASK18_XLLM_PR3011_KV_HEADROOM=0 TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0
export TASK18_XLLM_PR3011_TRITON_SEED="$seed" TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$overlay" TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha"

printf 'waiting-for-fuseep-owner-probe-terminal\n' >pair.phase
pid=$(cat "$preceding/queue.pid")
deadline=$((SECONDS+7200))
until [[ -s "$preceding/queue.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/queue.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/queue.exit") == 0 ]] || exit 77

for enabled in 1 0; do
    stage=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
    cp --reflink=auto --preserve=mode -- xllm "$stage/xllm"
    mkdir -- "$stage/runtime_table"
    cp -p -- "$swa/prefill_swa.py" "$swa/private_swa.py" "$stage/runtime_table/"
    printf '%s\n' "$stage" >"arm-$enabled-stage.path"
    printf 'running-runtime-table-cold32-5p5gib-prefill-rank-spread=%s\n' "$enabled" >pair.phase
    TASK18_XLLM_SPREAD_NEW_PREFILLS="$enabled" TASK18_XLLM_PR3011_RUN_STAGE="$stage" \
        TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$stage/xllm" \
        bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768 >"arm-$enabled.log" 2>&1
    run=$(realpath -e -- "$(cat "$stage/run.path")")
    [[ "$run" == "$root"/xllm-a3-pr3011-run.* ]]
    printf '%s\n' "$run" >"arm-$enabled-run.path"
    cmp -- "$ref_run/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
    [[ $(wc -l <"$run/swa-runtime-table.sha256") == 2 ]]
    python3 -B "$auditor" "$run" --engine xllm --receipt-tools "$receipt_tools" \
        --reference-tools "$root/aisbench-tools" --profiles 32768 >"arm-$enabled-sqlite.json.next"
    mv -- "arm-$enabled-sqlite.json.next" "arm-$enabled-sqlite.json"
    count=$(grep -cF '[spread_new_prefills] from=' "$run/rank-0.log" || true)
    printf '%s\n' "$count" >"arm-$enabled-sampled-rank-spread-count.txt"
    if [[ "$enabled" == 0 && "$count" != 0 ]]; then
        exit 78
    fi
done
printf 'cold32-5p5gib-prefill-rank-spread-both-arms-qualified\n' >pair.phase
