#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
root=$(realpath -- "$2")
preceding=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
auditor=$(realpath -- "$7")
receipt_tools=$(realpath -- "$8")
original=$(realpath -- "$9")
cd -- "$stage"
exec {guard}>pair.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

runner="$root/run-pr3011-decode-opportunity-Anrq2y.sh"
engine="$root/pr3011-cold-tier.Anrq2y/xllm"
donor="$root/pr3011-cold-tier.Ty3nkE"
engram="$root/engram-eager-recovery.KM1lzZ/deepseek_v41_engram.py"
engine_sha=824aa0808ad346c53ca5d5536e266d086655822b5be9391d610d2495aeb0e633
[[ "$original" == "$root"/xllm-a3-pr3011-run.* ]]
printf '%s\n' \
    "31c2ae51641ff687bfb0ea34cdd65772d58bdbfa10aaa817128734a4c1e174d6  $runner" \
    "$engine_sha  $engine" \
    "7d35e37de250a9ba0f4297c02803a86358e702cc1d7521ad36edf2186b0900c8  $donor/triton-seed/seed-manifest.json" \
    "621532fa99dbc5cf139023361f55cc11d27b42319a2cd34b10dfb106872d282b  $donor/deepseek_v41.py" \
    "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603  $engram" \
    "cf36ae572a1b3944dda1a995d0626f5079a24d4d20c4297a3f35c960b86abdf5  $original/aisbench/warmup_65536_validated.json" \
    "f786d39ced824df8bc08a34d430557e3ee69661f7c0a365445c564c38e4a9f38  $original/aisbench/formal_65536_validated.json" \
    "0eed35a8a8f7f1198a082d569aaf20d8a6965aa03631b1b3962c6d1981db2ab7  $original/fixed-answer-65536.json" \
    "23c79190831a563a270e0373a245d9114e9b2885caf32771d8c3de707179f64d  $auditor" \
    "81d116a25088496d504db99343dc18bbbc6560d433e878df1f81972b7002a5fd  $receipt_tools/audit_xllm_cold256.py" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $receipt_tools/export_sglang_receipt.py" |
    tee pair-inputs.sha256 | sha256sum --check --strict
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")
(cd -- "$root" && sha256sum --check --strict --quiet workload.sha256)

printf 'waiting-for-same-host-deepinfer-cold32-terminal\n' >pair.phase
pid=$(cat "$preceding/pacing.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$preceding/pacing.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/pacing.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
# Inspect any unsuccessful predecessor before attempting the shared devices.
[[ $(cat "$preceding/pacing.exit") == 0 ]] || exit 77

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_SCHEDULER_SHA="$engine_sha"
export TASK18_XLLM_PR3011_TRITON_SEED="$donor" TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$engram"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$donor/deepseek_v41.py"
unset TASK18_XLLM_PR3011_KV_HEADROOM
for option in 0 1; do
    arm=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
    cp --reflink=auto --preserve=mode -- "$engine" "$arm/xllm"
    printf '%s\n' "$arm" >"option-$option-stage.path"
    printf 'running-cold64-decode-opportunity-%s\n' "$option" >pair.phase
    TASK18_XLLM_PR3011_RUN_STAGE="$arm" TASK18_XLLM_PR3011_SCHEDULER_ENGINE="$arm/xllm" \
        TASK18_XLLM_PR3011_DECODE_OPPORTUNITY="$option" \
        bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 65536 >"option-$option.log" 2>&1
    run=$(realpath -- "$(cat "$arm/run.path")")
    [[ "$run" == "$root"/xllm-a3-pr3011-run.* ]]
    [[ $(cat "$run/exclusive-decode-opportunity.txt") == "$option" ]]
    printf '%s\n' "$run" >"option-$option-run.path"
    python3 -B "$auditor" "$run" --engine xllm --profiles 65536 \
        --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" >"option-$option-native.json"
    python3 -B - "$original" "$run" "option-$option-native.json" "$receipt_tools/audit_xllm_cold256.py" "$option" \
        >"option-$option-sqlite.json.next" <<'PY'
import hashlib
import json
import shlex
import sys
from pathlib import Path
from runpy import run_path

reference, current, report_path, helper = map(Path, sys.argv[1:5])
option = sys.argv[5]
for rank in range(16):
    name = f"rank-{rank}.argv"
    def args(root):
        return [word.replace(str(root), "<run>") for word in shlex.split((root / name).read_text())]
    if args(reference) != args(current):
        raise ValueError(f"Rank {rank} effective 64K runner arguments differ")
message = "Colocated exclusive Decode opportunity after Prefill"
triggered = any(message in path.read_text(errors="replace") for path in current.glob("rank-*.log"))
if triggered != (option == "1"):
    raise ValueError(f"Decode opportunity was observed as {triggered} with option {option}")
report = json.loads(report_path.read_bytes())
formal, = (phase for phase in report["phases"] if phase["phase"] == "formal")
latency = run_path(str(helper))["summarize_latency"](formal["timestamps_s"])
formal["latency_ms"] = {key: round(value, 1) for key, value in latency.items()}
raw = (current / "aisbench/ownership.jsonl").read_bytes()
owners = [json.loads(line) for line in raw.splitlines()]
if not owners or any((row["task_pids"], row["foreign_processes"]) != (16, 0) for row in owners):
    raise ValueError("Unexpected device ownership during the 64K measurement")
report["device_ownership"] = {"samples": len(owners), "task_pids": 16, "foreign_pids": 0,
                              "sha256": hashlib.sha256(raw).hexdigest()}
report["exclusive_decode_opportunity"] = {"setting": int(option), "triggered_in_run": triggered}
print(json.dumps(report, indent=2))
PY
    mv -- "option-$option-sqlite.json.next" "option-$option-sqlite.json"
done
printf 'both-cold64-decode-opportunity-arms-complete\n' >pair.phase
