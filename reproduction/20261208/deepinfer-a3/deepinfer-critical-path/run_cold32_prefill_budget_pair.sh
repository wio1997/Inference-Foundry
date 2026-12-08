#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
root=$(realpath -- "$2")
reference=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
recovery=${7:-}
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

original="$reference/run_yoco140_alltoall_remaining.sh"
printf '%s\n' \
    "43ab5f5b8bd3212bcdd8111d359e19b836e0c62e631957cf06f2e03b99a2dd61  $original" \
    "ef895c123e95b0a22462d0dd00e5fa4c2b542596dc892ddbd1cc88daee1a3828  $root/model-controls.sha256" \
    "ce46d7e7819fbf620716167adde5c9224e01277899d03f1f60dc880879d08d4b  $reference/attention_backend.py" \
    "5865bd743ebb5d388f92568ab5c87149a91f09ed904c9c56ca1421366231d6e2  $reference/attention_prefill_packed.py" \
    "3eba34a8e6c24ab0430c632269b3e4dd514c15649abb0132794317e0c6de5e4a  $reference/model-overlay.json" \
    "f9884f0ad5f717fc803426adbdd1f168f98e34c6a88b84741202526ca2a90efb  $reference/moe_candidate.py" \
    "d8381813543b09a5ad26925b11bef2ccddb17c93526b902bb9e96c843aaacba0  $root/aisbench-tools/analyze_stream_timeline.py" \
    "23c79190831a563a270e0373a245d9114e9b2885caf32771d8c3de707179f64d  audit_native_four_tier_receipts.py" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  export_sglang_receipt.py" |
    tee pair-inputs.sha256 | sha256sum --check --strict
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

compile_seed=
if [[ -n "$recovery" ]]; then
    recovery=$(realpath -- "$recovery")
    [[ $(cat "$recovery/pair.exit") == 1 && $(cat "$recovery/pair.phase") == running-cold32-prefill-12288 ]]
    compile_seed=$(realpath -- "$(cat "$recovery/arm-12288/active-run.path")")
    [[ "$compile_seed" == "$root"/deepinfer-pr285/single-run.* ]]
    [[ -z $(docker ps -aq --filter "name=task18-deepinfer285-${compile_seed##*.}") ]]
    printf '%s\n' 'ac8bd2a76019df05c63189daffbc7e8ff16011b69cd41764cdc19f1736543843  seed_deepinfer_triton_cache.py' |
        sha256sum --check --strict
    python3 -B - "$compile_seed/aisbench" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
warmup, formal = (json.loads((path / f"{phase}_32768_validated.json").read_bytes())
                  for phase in ("warmup", "formal"))
for item, count in ((warmup, 16), (formal, 32)):
    request = item["request"]
    assert (request["input_tokens"], request["output_tokens"], request["successful"]) == (32768, 1024, count)
    assert request["exact_actual_inputs_match_shared_dataset"]
affected = [item for item in (warmup, formal) if not item["steady_activity_passed"]]
assert len(affected) == 1
assert any(name.startswith("triton/") and name.endswith(".npubin")
           for name in affected[0]["changed_compile_artifacts"])
rows = [json.loads(line) for line in (path / "ownership.jsonl").read_text().splitlines()]
assert rows and all((row["task_pids"], row["foreign_processes"]) == (16, 0) for row in rows)
PY
fi

overlay_files=(attention_backend.py attention_prefill_packed.py model-overlay.json moe_candidate.py
               packed-overlay.sha256 probe_deepinfer_head32_quality.py run_xllm_aisbench.py seed_physical_ca.py)
(
    cd -- "$reference"
    sha256sum -- "${overlay_files[@]}" >"$stage/overlay-files.sha256"
    cd -- packed-source
    find . -type f -print0 | sort -z | xargs -0 sha256sum -- >"$stage/packed-source.sha256"
)
for budget in 12288 8192; do
    arm="$stage/arm-$budget"
    mkdir -- "$arm"
    for file in "${overlay_files[@]}"; do
        cp -p -- "$reference/$file" "$arm/"
    done
    cp -a --reflink=auto -- "$reference/packed-source" "$arm/"
    (cd -- "$arm" && sha256sum --check --strict --quiet "$stage/overlay-files.sha256")
    (cd -- "$arm/packed-source" && sha256sum --check --strict --quiet "$stage/packed-source.sha256")
    if [[ -n "$compile_seed" ]]; then
        cp -p -- seed_deepinfer_triton_cache.py "$arm/"
    fi
done
python3 -B - "$original" "$compile_seed" <<'PY' >launcher-contrast.json
from hashlib import sha256
import json
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_bytes()
setting = b"    source /deepinfer-source/deploy/ascend_910c/performance.env\n"
budget = b"--max-num-batched-tokens 8192"
assert source.count(setting) == source.count(budget) == 1
assert b"export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL" not in source
if sys.argv[2]:
    helper = b'"$root/seed_deepinfer_triton_cache.py"'
    original_seed, = (line for line in source.splitlines(keepends=True)
                      if line.startswith(b'ionice ') and b'"$launcher_dir/seed_physical_ca.py"' in line)
    assert source.count(helper) == 1
    source = source.replace(helper, b'"$launcher_dir/seed_deepinfer_triton_cache.py"')
    source = source.replace(original_seed, b'if [[ -z "${TASK18_DEEPINFER_SEED_RUN:-}" ]]; then\n    '
                            + original_seed + b"fi\n")
control = source.replace(setting, setting + b"    export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=4\n")
candidate = control.replace(budget, b"--max-num-batched-tokens 12288")
for name, body in ((8192, control), (12288, candidate)):
    Path(f"arm-{name}/launch.sh").write_bytes(body)
print(json.dumps({"control_launcher_sha256": sha256(control).hexdigest(),
                  "candidate_launcher_sha256": sha256(candidate).hexdigest(),
                  "fixed_any_interval": 4, "order": [12288, 8192],
                  "candidate_seeded_after_compile_activity": bool(sys.argv[2]),
                  "only_change": ["--max-num-batched-tokens", 8192, 12288]}, indent=2))
PY

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$root/deepinfer-pr285/single-run.BBogNF"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=32768
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=1200 TASK18_DEEPINFER_PHASE_SECONDS=1800
unset TASK18_DEEPINFER_SEED_RUN
for budget in 12288 8192; do
    arm="$stage/arm-$budget"
    bash -n "$arm/launch.sh"
    printf 'running-cold32-prefill-%s\n' "$budget" >pair.phase
    seed=
    if [[ "$budget" == 12288 ]]; then
        seed=$compile_seed
    fi
    TASK18_DEEPINFER_PACKED_PREFILL_DIR="$arm" TASK18_DEEPINFER_SEED_RUN="$seed" \
        bash "$arm/launch.sh" "$model" "$pool" formal >"arm-$budget.log" 2>&1
    run=$(realpath -- "$(cat "$arm/active-run.path")")
    [[ "$run" == "$root"/deepinfer-pr285/single-run.* ]]
    grep -F "max_num_batched_tokens=$budget" "$run/engine.log" >/dev/null
    python3 -B audit_native_four_tier_receipts.py "$run" --engine deepinfer --receipt-tools "$stage" \
        --reference-tools "$root/aisbench-tools" --profiles 32768 >"arm-$budget-sqlite.json.next"
    cp -- "$run/aisbench/ownership.jsonl" "arm-$budget-ownership.jsonl"
    python3 -B - "arm-$budget-ownership.jsonl" <<'PY'
import json
from pathlib import Path
import sys

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert rows and all((row["task_pids"], row["foreign_processes"]) == (16, 0) for row in rows)
PY
    mv -- "arm-$budget-sqlite.json.next" "arm-$budget-sqlite.json"
done
printf 'both-cold32-prefill-budget-arms-verified\n' >pair.phase
