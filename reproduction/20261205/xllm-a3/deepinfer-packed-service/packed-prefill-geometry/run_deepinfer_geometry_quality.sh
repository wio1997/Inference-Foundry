#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "${1:?DeepInfer task root required}")
pair=$(realpath -- "${2:?Completed 64K geometry pair required}")
model=$(realpath -- "${3:?Pinned model directory required}")
pool=$(realpath -- "${4:?Shared device lock directory required}")
legacy=$(realpath -- "${5:?Legacy device lock directory required}")
prior=$(realpath -- "${6:?Preceding on-node device job directory required}")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ "$pair" == "$root/log/deepinfer-packed-geometry-pair."* && $(cat "$pair/pair.exit") == 0 ]]
[[ "$stage" == "$root/log/deepinfer-packed-geometry-quality."* ]]
[[ -s "$stage/probe_deepinfer_head32_quality.py" ]]
cd "$stage"
exec {quality_fd}<>"$root/log/deepinfer-head32-quality.lock"
flock -n "$quality_fd"

for arm in original geometry-128; do
  test "$(cat "$pair/$arm.exit")" = 0
  cp -a "$pair/$arm" "$stage/$arm"
  cp "$stage/probe_deepinfer_head32_quality.py" "$stage/$arm/"
  python3 - "$stage/$arm/run_deepinfer_pr285_single.sh" <<'PY'
from pathlib import Path
import sys

launcher = Path(sys.argv[1])
content = launcher.read_text()
call = 'python3 - "${prefill_variant:-stock}" < "$launcher_dir/probe_deepinfer_head32_quality.py"'
if content.count(call) != 1:
    raise ValueError("Expected exactly one launcher invocation of the retrieval probe")
launcher.write_text(content.replace(call, call.replace(" < ", " --input-tokens 65536 < "), 1))
PY
  bash -n "$stage/$arm/run_deepinfer_pr285_single.sh"
  (cd "$stage/$arm" && sha256sum --strict --quiet -c packed-overlay.sha256)
done

printf 'waiting-preceding-job\n' >phase.txt
exec {prior_fd}<"$prior/model-probe.lock"
flock -s -w 180000 "$prior_fd"
test -s "$prior/model-probe.exit"
exec {prior_fd}<&-

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1
export TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=7200 TASK18_DEEPINFER_PHASE_SECONDS=1800
export DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE=0
unset TASK18_DEEPINFER_RETRY_PROFILES TASK18_DEEPINFER_SEED_RUN TASK18_DEEPINFER_ROUTING_OVERLAY
unset TASK18_DEEPINFER_PREFILL_OVERLAY TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS
for arm in original geometry-128; do
  printf '%s\n' "$arm" >phase.txt
  export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/$arm"
  timeout --kill-after=50 10000 bash "$stage/$arm/run_deepinfer_pr285_single.sh" "$model" "$pool" quality >"$arm.log" 2>&1
  run=$(realpath -- "$(cat "$root/log/active-deepinfer-pr285-quality.txt")")
  [[ "$run" == "$root/deepinfer-pr285/single-run."* && -s "$run/quality.json" ]]
  printf '%s\n' "$run" >"$arm.path"
  cp "$run/quality.json" "$arm.json"
done
python3 - <<'PY' >quality-comparison.json.next
import json
from pathlib import Path

original, candidate = [json.loads(Path(f"{arm}.json").read_text()) for arm in ("original", "geometry-128")]
for result in (original, candidate):
    assert (result["input_tokens"], result["concurrency"]) == (65536, 16)
    assert len(result["cases"]) == 16 and len(result["short_controls"]) == 2
for field in ("cases", "short_controls"):
    assert [row["input_fingerprint"] for row in original[field]] == [
        row["input_fingerprint"] for row in candidate[field]
    ]

def correct(result, field):
    return sum(row["retrieved_only_expected_code"] for row in result[field])

print(json.dumps({
    "cases": 16,
    "original_correct": correct(original, "cases"),
    "geometry_128_correct": correct(candidate, "cases"),
    "original_short_controls_correct": correct(original, "short_controls"),
    "geometry_128_short_controls_correct": correct(candidate, "short_controls"),
}, indent=2))
PY
mv quality-comparison.json.next quality-comparison.json
