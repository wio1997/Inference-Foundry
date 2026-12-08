#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
original=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
[[ "$stage" == "$root/log/"* && "$original" == "$root/log/"* ]]
cd "$stage"
exec {guard}>candidate.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >candidate.exit.next
    mv -- candidate.exit.next candidate.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$original/candidate.exit") == 1 ]]
seed=$(realpath -- "$(cat "$original/candidate.run")")
[[ "$seed" == "$root/deepinfer-pr285/single-run."* ]]
[[ ! -e candidate ]]
cp -a --reflink=auto "$original/candidate" candidate
cmp -- candidate/packed-overlay.sha256 "$seed/packed-overlay.sha256"
python3 -B - "$seed" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "aisbench"
warmup = json.loads((root / "warmup_131072_validated.json").read_bytes())
formal = json.loads((root / "formal_131072_validated.json").read_bytes())
assert not warmup["steady_activity_passed"] and formal["steady_activity_passed"]
launcher = Path("candidate/run_deepinfer_pr285_single.sh")
script = launcher.read_text()
anchor = '  --phase-seconds "$phase_seconds" "${profile_args[@]}"\n'
assert script.count(anchor) == 1
quality = r'''
timeout --kill-after=20 1500 docker exec -i --env no_proxy=127.0.0.1,localhost "$name" \
  python3 -B - packed-swa-metadata --input-tokens 131072 --url http://127.0.0.1:18538/v1/completions \
  <"$launcher_dir/probe_deepinfer_head32_quality.py" >"$out/fixed-answer-131072.json.next"
mv -- "$out/fixed-answer-131072.json.next" "$out/fixed-answer-131072.json"
'''
launcher.with_name("run_deepinfer_seeded_metadata.sh").write_text(script + quality)
PY
bash -n candidate/run_deepinfer_seeded_metadata.sh

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=131072
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=7200 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/candidate" DEEPINFER_TASK18_PACKED_FUSED_PAGE_MERGE=0
export TASK18_DEEPINFER_SEED_RUN="$seed"
unset TASK18_DEEPINFER_ROUTING_OVERLAY TASK18_DEEPINFER_PREFILL_OVERLAY
unset TASK18_DEEPINFER_FORWARD_MODE_OVERLAY TASK18_DEEPINFER_YOCO_KEEP_TOKENS
bash candidate/run_deepinfer_seeded_metadata.sh "$model" "$pool" formal >candidate.log 2>&1
