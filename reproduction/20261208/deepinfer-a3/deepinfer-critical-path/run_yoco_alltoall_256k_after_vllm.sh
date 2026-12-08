#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
previous=$(realpath -- "$3")
reference=$(realpath -- "$4")
quality_seed=$(realpath -- "$5")
model=$(realpath -- "$6")
pool=$(realpath -- "$7")
legacy=$(realpath -- "$8")
[[ "$stage" == "$root"/log/deepinfer-yoco-a2a-cold256.* && "$previous" == "$root"/log/deepinfer-yoco-a2a-remaining-tiers.* ]]
[[ "$quality_seed" == "$root"/deepinfer-pr285/single-run.* && $(cat "$previous/formal.exit") == 1 ]]
cd -- "$stage"
exec {guard}>formal.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >formal.exit.next
    mv -- formal.exit.next formal.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet inputs.sha256
stopped=$(realpath -- "$(cat "$previous/candidate/active-run.path")")
[[ "$stopped" == "$root"/deepinfer-pr285/single-run.* ]]
python3 -B - "$stopped/aisbench/ownership.jsonl" <<'PY'
import json
from pathlib import Path
import sys

cases = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert cases[-1]["phase"] == "warmup_262144_during" and cases[-1]["foreign_processes"] > 0
PY
[[ ! -e "$stopped/aisbench/formal_262144_validated.json" ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$quality_seed/container.id")" 2>/dev/null || true) != true ]]
(
    cd "$model"
    sha256sum --check --strict --quiet "$root/model-controls.sha256"
)

pid=$(cat "$reference/sequence.pid")
deadline=$((SECONDS + 20000))
printf 'waiting-deepinfer-host-vllm-reference\n' >formal.phase
until [[ -s "$reference/sequence.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
cp -- "$reference/sequence.exit" vllm-observed.exit
if [[ $(cat vllm-observed.exit) != 0 ]]; then
    printf 'classify-predecessor-container-exit-before-device-reuse\n' >formal.phase
    exit 76
fi
mkdir candidate
cp -a --reflink=auto "$previous/candidate"/{attention_backend.py,attention_prefill_packed.py,model-overlay.json,moe_candidate.py,packed-overlay.sha256,packed-source,probe_deepinfer_head32_quality.py,run_xllm_aisbench.py,run_yoco140_alltoall_remaining.sh,seed_physical_ca.py} candidate/
(
    cd candidate
    sha256sum --check --strict --quiet packed-overlay.sha256
    printf '%s  %s\n' f9884f0ad5f717fc803426adbdd1f168f98e34c6a88b84741202526ca2a90efb moe_candidate.py \
        | sha256sum --check --strict --quiet
    printf '%s  %s\n' 43ab5f5b8bd3212bcdd8111d359e19b836e0c62e631957cf06f2e03b99a2dd61 run_yoco140_alltoall_remaining.sh \
        | sha256sum --check --strict --quiet
)
python3 -B - candidate/model-overlay.json <<'PY'
import json
from pathlib import Path
import sys

record = Path(sys.argv[1])
contents = json.loads(record.read_text())
contents["fixed_answer_profiles"] = [262144]
record.write_text(json.dumps(contents, indent=2) + "\n")
PY

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage/candidate"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$quality_seed"
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700
export TASK18_DEEPINFER_RETRY_PROFILES=262144 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
unset TASK18_DEEPINFER_SEED_RUN
printf 'starting-cold256-alltoall-after-reference\n' >formal.phase
bash candidate/run_yoco140_alltoall_remaining.sh "$model" "$pool" formal
