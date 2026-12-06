#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
model=$(realpath -- "$2")
pool=$(realpath -- "$3")
legacy=$(realpath -- "$4")
cd "$root"
phase=log/vllm-peer-reference-after-xllm
exec {guard}>"$phase.queue.lock"
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >"$phase.exit.next"
    mv -f -- "$phase.exit.next" "$phase.exit"
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS+43200))
while :; do
    acl=$(cat log/active-v41-acl-candidate.txt)
    [[ "$acl" == "$root/log/v41-acl-candidate.repaired."* ]]
    if [[ -s "$acl/trial-driver/trial.exit" && $(cat "$acl/trial-driver/trial.exit") == 0 ]]; then
        break
    fi
    ((SECONDS < deadline)) || exit 75
    sleep 60
done
run=$(cat log/active-xllm-v41-acl-trial.txt)
[[ "$run" == "$root/xllm-v41-acl-trial."* ]]
read -r engine_sha <"$acl/engine.sha256"
read -r measured_engine _ <"$run/build.sha256"
[[ "$engine_sha" =~ ^[0-9a-f]{64}$ && "$engine_sha" == "$measured_engine" ]]
python3 - "$run" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
root = run / "aisbench"
scope = json.loads((root / "measurement_scope.json").read_text())
assert scope["runtime_profile"] == "current"
assert scope["smoke_draft_verification"]["target_graph_replay_ranks"] == 16
for length in (32768, 65536, 131072, 262144):
    receipt = json.loads((root / f"formal_{length}_validated.json").read_text())
    assert receipt["steady_activity_passed"]
    assert receipt["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
    measured = receipt["aisbench"]
    assert (measured["input_tokens"], measured["output_tokens"], measured["successful_requests"],
            measured["configured_concurrency"]) == (length, 1024, 32, 16)
PY

touch "$phase.benchmark.lock"
TASK18_LEGACY_NPU_LOCK_DIR="$legacy" bash "$root/run_vllm_reference_single.sh" "$model" "$pool" "$phase.benchmark.lock"
