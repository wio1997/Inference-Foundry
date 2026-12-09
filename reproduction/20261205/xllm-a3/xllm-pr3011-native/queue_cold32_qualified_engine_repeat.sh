#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
predecessor=$(realpath -e -- "$3")
model=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
audit=$(realpath -e -- "$7")
receipt_tools=$(realpath -e -- "$8")
mode=${9:-repeat}
case "$mode" in
    repeat) predecessor_kind=pair ;;
    eager-cap2048) predecessor_kind=queue ;;
    mc2-cold32) predecessor_kind=pacing ;;
    separate-shared-prefill) predecessor_kind=pair ;;
    repeat-serial-shared-prefill) predecessor_kind=primary ;;
    prefix-diagnostic-shared-prefill) predecessor_kind=primary ;;
    one-token-diagnostic-shared-prefill|one-token-c1-diagnostic-shared-prefill) predecessor_kind=pair ;;
    one-token-c1-control|one-token-c1-route) predecessor_kind=repeat ;;
    overlap-shared-prefill) predecessor_kind=pair ;;
    reuse-dispatch-shared-prefill) predecessor_kind=primary ;;
    *) exit 64 ;;
esac
cd -- "$job"
exec {guard}>repeat.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >repeat.exit.next
    mv -f -- repeat.exit.next repeat.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict upload.sha256
[[ $(cat "$reference/pair.exit") == 0 ]]
original=$(realpath -e -- "$(cat "$reference/option-0-run.path")")
root=$(dirname -- "$original")
runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engine="$root/pr3011-cold-tier.Anrq2y/xllm"
seed="$root/pr3011-triton-seed.MbGYxJ"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
printf '%s\n' \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
    "$engine_sha  $engine" \
    "7c470e10bd0d3aa02bde3c70fb941eb4221d679c562789014d93c48227879917  $seed/triton-seed/seed-manifest.json" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" \
    "1dd96a3852b53398cf15fd48b5be463a0a922e2bee3b9642d97286e41dbb9b1b  $reference/option-0-sqlite.json" \
    "82dc83f8e082a29b0cb705cfadaa899ee0a83ff2e6e5d668b780f2057f7b86fe  $original/fixed-answer-32768.json" |
    sha256sum --check --strict
(cd -- "$root" && sha256sum --check --quiet --strict workload.sha256)
(cd -- "$model" && sha256sum --check --quiet --strict "$root/model-controls.sha256")
if [[ "$mode" == one-token-c1-route ]]; then
    engine=$(realpath -e -- "${10}")
    engine_sha=4c653544d82250a2e9e0ad3d6fec02166812dc33a224e4680def2c4b2816b675
    printf '%s  %s\n' "$engine_sha" "$engine" | sha256sum --check --strict
fi

if [[ "$mode" == eager-cap2048 ]]; then
    overlay=$(mktemp -d -- "$root/cold32-eager-cap2048.XXXXXX")
    base_model="$root/reference-images/xllm-a3-pr3011/package/xllm/python/models/deepseek_v41.py"
    python3 -B "$job/prepare_cold32_eager_cap2048.py" "$base_model" "$overlay/deepseek_v41.py"
    printf '%s\n' "9b5a121dd9ec4810a8ed861e101115a6468de4a2ea8a97714076fa55209ef3a2  $root/run_xllm_aisbench.py" |
        sha256sum --check --strict
    cp -p -- "$root/run_xllm_aisbench.py" "$overlay/"
    (cd -- "$overlay" && sha256sum deepseek_v41.py run_xllm_aisbench.py) >eager-overlay.sha256
    printf '%s\n' "$overlay" >eager-overlay.path
    export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$overlay/deepseek_v41.py"
fi
if [[ "$mode" == *-shared-prefill ]]; then
    overlay=$(mktemp -d -- "$root/cold32-separate-shared-prefill.XXXXXX")
    base_model="$root/reference-images/xllm-a3-pr3011/package/xllm/python/models/deepseek_v41.py"
    prepare_args=()
    if [[ "$mode" == overlap-shared-prefill ]]; then
        prepare_args+=(--overlap)
    elif [[ "$mode" == reuse-dispatch-shared-prefill ]]; then
        prepare_args+=(--reuse-dispatch)
    fi
    python3 -B "$job/prepare_cold32_prefill_shared_expert.py" "$base_model" "$overlay/deepseek_v41.py" "${prepare_args[@]}"
    printf '%s\n' "9b5a121dd9ec4810a8ed861e101115a6468de4a2ea8a97714076fa55209ef3a2  $root/run_xllm_aisbench.py" |
        sha256sum --check --strict
    cp -p -- "$root/run_xllm_aisbench.py" "$overlay/"
    sha256sum "$overlay/deepseek_v41.py" >prefill-shared-overlay.sha256
    export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$overlay/deepseek_v41.py"
fi
if [[ "$mode" == mc2-cold32 ]]; then
    ranks=$(mktemp -- "$root/launch-pr3011-cold32-mc2.XXXXXX.sh")
    revised_runner=$(mktemp -- "$root/run-pr3011-cold32-mc2.XXXXXX.sh")
    python3 -B - "$root/launch_xllm_pr2844_ranks.sh" "$ranks" "$runner" "$revised_runner" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

original_ranks, ranks, original_runner, runner = map(Path, sys.argv[1:])
raw = original_ranks.read_bytes()
assert sha256(raw).hexdigest() == "1c14db441013e759a355c2e265b136136f92d2347596e3d8a5343b085830fb30"
old = b"common+=(--enable_mega_moe=true)"
assert raw.count(old) == 1 and b"--enable_fused_mc2=1" in raw
ranks.write_bytes(raw.replace(old, b"common+=(--enable_mega_moe=false)", 1))
launcher = original_runner.read_text()
anchor = "$XLLM_TASK_ROOT/launch_xllm_pr2844_ranks.sh"
assert launcher.count(anchor) == 2
runner.write_text(launcher.replace(anchor, "$XLLM_TASK_ROOT/" + ranks.name))
PY
    bash -n "$ranks"
    bash -n "$revised_runner"
    sha256sum "$ranks" "$revised_runner" >mc2-launchers.sha256
    runner=$revised_runner
fi
diagnostic=
diagnostic_report=
case "$mode" in
    prefix-diagnostic-shared-prefill)
        diagnostic=probe_xllm_cold32_prefix_repeat.py
        diagnostic_report=prefix-diagnostic.json
        ;;
    one-token-diagnostic-shared-prefill|one-token-c1-diagnostic-shared-prefill|one-token-c1-control|one-token-c1-route)
        diagnostic=probe_xllm_cold32_one_token_repeat.py
        diagnostic_report=one-token-diagnostic.json
        ;;
esac
if [[ -n "$diagnostic" ]]; then
    diagnostic_ranks=$(mktemp -- "$root/launch-pr3011-cold32-prefix-diagnostic.XXXXXX.sh")
    diagnostic_runner=$(mktemp -- "$root/run-pr3011-cold32-prefix-diagnostic.XXXXXX.sh")
    python3 -B - "$root/launch_xllm_pr2844_ranks.sh" "$diagnostic_ranks" "$runner" "$diagnostic_runner" "$mode" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

rank_source, rank_diagnostic, original, diagnostic = map(Path, sys.argv[1:5])
raw = rank_source.read_bytes()
if sha256(raw).hexdigest() != "1c14db441013e759a355c2e265b136136f92d2347596e3d8a5343b085830fb30":
    raise ValueError("Unexpected prefix diagnostic rank source")
prefix = b"--enable_prefix_cache=true "
if raw.count(prefix) != 1:
    raise ValueError("Expected exactly one prefix cache flag")
rank_diagnostic.write_bytes(raw.replace(prefix, b"--enable_prefix_cache=false ", 1))
source = original.read_text()
rank_anchor = "$XLLM_TASK_ROOT/launch_xllm_pr2844_ranks.sh"
if source.count(rank_anchor) != 2:
    raise ValueError("Expected the pinned launcher rank entry points")
source = source.replace(rank_anchor, "$XLLM_TASK_ROOT/" + rank_diagnostic.name)
if sys.argv[5] == "one-token-c1-route":
    trace_anchor = '-e "XLLM_COLOCATED_DECODE_AFTER_PREFILL=$TASK18_XLLM_PR3011_DECODE_OPPORTUNITY")'
    if source.count(trace_anchor) != 1:
        raise ValueError("Expected the pinned Docker environment boundary")
    source = source.replace(trace_anchor, trace_anchor[:-1] + " -e XLLM_COLD32_PREFILL_TRACE=1)")
anchor = 'date -Iseconds >"$run/smoke-passed"\n'
if source.count(anchor) != 1:
    raise ValueError("Expected the pinned launcher readiness boundary")
extra = """diagnostic_args=()
if [[ "${TASK18_PREFIX_C1_ONLY:-0}" == 1 ]]; then
    diagnostic_args+=(--c1-only)
fi
python3 -B "$TASK18_PREFIX_DIAGNOSTIC" "$TASK18_PREFIX_SOURCE_RUN" "$run" "${diagnostic_args[@]}" >"$run/$TASK18_PREFIX_REPORT.next"
mv -f -- "$run/$TASK18_PREFIX_REPORT.next" "$run/$TASK18_PREFIX_REPORT"
exit 0
"""
diagnostic.write_text(source.replace(anchor, anchor + extra, 1))
PY
    bash -n "$diagnostic_ranks"
    bash -n "$diagnostic_runner"
    sha256sum "$diagnostic_ranks" "$diagnostic_runner" >prefix-diagnostic-launchers.sha256
    runner=$diagnostic_runner
    export TASK18_PREFIX_DIAGNOSTIC="$job/$diagnostic"
    export TASK18_PREFIX_REPORT="$diagnostic_report"
    export TASK18_PREFIX_SOURCE_RUN="$original"
    if [[ "$mode" == one-token-c1-diagnostic-shared-prefill || "$mode" == one-token-c1-control || "$mode" == one-token-c1-route ]]; then
        export TASK18_PREFIX_C1_ONLY=1
    fi
    if [[ "$mode" == one-token-c1-control || "$mode" == one-token-c1-route ]]; then
        unset TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY
    fi
fi

printf 'waiting-for-predecessor-%s\n' "$mode" >repeat.phase
pid=$(cat "$predecessor/$predecessor_kind.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$predecessor/$predecessor_kind.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/$predecessor_kind.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$predecessor/$predecessor_kind.exit") == 0 ]] || exit 77

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha"
export TASK18_XLLM_PR3011_TRITON_SEED="$seed" TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
export TASK18_XLLM_PR3011_DECODE_OPPORTUNITY=0
arm=$(mktemp -d -- "$root/pr3011-cold-tier.XXXXXX")
cp --reflink=auto --preserve=mode -- "$engine" "$arm/xllm"
printf '%s\n' "$arm" >arm.path
printf 'running-primary-cold32-%s\n' "$mode" >repeat.phase
TASK18_XLLM_PR3011_RUN_STAGE="$arm" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$arm/xllm" \
    bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768 >serving.log 2>&1
run=$(realpath -- "$(cat "$arm/run.path")")
[[ "$run" == "$root"/xllm-a3-pr3011-run.* ]]
[[ $(cat "$run/exclusive-decode-opportunity.txt") == 0 ]]
if [[ -n "$diagnostic" ]]; then
    [[ -s "$run/$diagnostic_report" ]]
    if [[ "$mode" == one-token-c1-control || "$mode" == one-token-c1-route ]]; then
        [[ ! -e "$run/mega-moe-eager-overlay.sha256" ]]
    fi
    if [[ "$mode" == one-token-c1-route ]]; then
        python3 -B "$job/audit_cold32_first_token_dp.py" "$run" >first-token-dp.json.next
        mv -f -- first-token-dp.json.next first-token-dp.json
    fi
    printf '%s\n' "$run" >repeat-run.path
    printf 'primary-cold32-%s-complete\n' "${mode%-shared-prefill}" >repeat.phase
    exit 0
fi
cmp -- "$original/fixed-answer-32768.json" "$run/fixed-answer-32768.json"
printf '%s\n' "$run" >repeat-run.path
if [[ "$mode" == eager-cap2048 ]]; then
    [[ $(cat "$run/mega-moe-eager-overlay.sha256") == "$(head -n1 eager-overlay.sha256 | cut -d ' ' -f1)" ]]
    grep -H -m1 'TASK18_EAGER_MEGA_MOE dispatch_rows=[0-9]* call_rows=2048' "$run"/rank-*.log >eager-capacity-observed.log
fi
if [[ "$mode" == mc2-cold32 ]]; then
    python3 -B - "$run" <<'PY' >mc2-ranks-verified.json
import json
from pathlib import Path
import shlex
import sys

root = Path(sys.argv[1])
for rank in range(16):
    args = shlex.split((root / f"rank-{rank}.argv").read_text())
    assert args.count("--enable_mega_moe=false") == args.count("--enable_fused_mc2=1") == 1
print(json.dumps({"verified_rank_configs": 16, "enable_mega_moe": False, "enable_fused_mc2": 1}))
PY
fi
if [[ "$mode" == *-shared-prefill ]]; then
    [[ $(cat "$run/mega-moe-eager-overlay.sha256") == "$(cut -d ' ' -f1 prefill-shared-overlay.sha256)" ]]
    grep -H -m1 -F TASK18_PREFILL_SHARED_EXPERT "$run"/rank-*.log >prefill-shared-expert-observed.log
    if [[ "$mode" == reuse-dispatch-shared-prefill ]]; then
        grep -H -m1 -F TASK18_PREFILL_DISPATCH_REUSE "$run"/rank-*.log >prefill-dispatch-reuse-observed.log
    fi
fi
python3 -B "$audit" "$run" --engine xllm --profiles 32768 \
    --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" >repeat-sqlite.json.next
mv -f -- repeat-sqlite.json.next repeat-sqlite.json
printf 'primary-cold32-%s-complete\n' "$mode" >repeat.phase
