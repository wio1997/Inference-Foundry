#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
previous=$(realpath -- "$2")
candidate=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
stage=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$stage"
[[ "$previous" == "$root"/xllm-v41-acl-trial.* && "$candidate" == "$root"/log/v41-acl-candidate.repaired.* ]]
exec {guard}>timeout-followup.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >followup.exit.next; mv -- followup.exit.next followup.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet preparation.sha256

wait_owned_monitors() {
    python3 - "$1" "$2" <<'PY'
from pathlib import Path
import sys,time
watch=Path(sys.argv[1]).read_text().splitlines()
deadline=time.monotonic()+int(sys.argv[2])
def still_running(row):
    pid,tick=row.split()
    try:
        state=(Path("/proc")/pid/"stat").read_text().rsplit(")",1)[1].split()
    except FileNotFoundError:
        return False
    return state[0] != "Z" and state[19] == tick
while any(still_running(row) for row in watch):
    if time.monotonic()>=deadline:
        raise SystemExit(75)
    time.sleep(45)
PY
}

wait_owned_monitors original-run.tsv 18000
if [[ -s "$previous/aisbench/formal_262144_validated.json" ]]; then
    printf '%s\n' 'Existing formal 256K receipt retained; no retry.' >trigger.txt
    exit 0
fi
failure="$previous/aisbench/formal_262144_failure.json"
if [[ -s "$failure" ]]; then
    python3 - "$failure" <<'PY'
import json,sys
from pathlib import Path
result=json.loads(Path(sys.argv[1]).read_bytes())
assert (result['phase'], result['input_tokens'], result['phase_limit_seconds']) == ('formal', 262144, 10800)
assert result.get('exit_code') == 124 or result.get('deadline') == 'campaign'
PY
elif [[ -s original-campaign.path ]]; then
    campaign=$(realpath -- "$(cat original-campaign.path)")
    [[ "$campaign" == "$root"/log/xllm-formal-long-phase-recovery.* ]]
    test "$(cat "$campaign/recovery.exit")" = 1
    grep -Fxq 'TimeoutError: Benchmark phase formal_262144 exceeded its deadline' "$campaign/recovery.log"
    python3 - "$campaign/final-recovery-plan.json" "$previous/aisbench/phase_boundaries.jsonl" <<'PY'
import json, sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_bytes())
assert (plan['phase_limit_seconds'], plan['campaign_limit_seconds']) == (10800, 43200)
boundaries = [json.loads(row) for row in Path(sys.argv[2]).read_text().splitlines()]
started, stopped = (event for event in boundaries if event['phase'] == 'formal'
                    and event['input_tokens'] == 262144)
assert (started['stage'], stopped['stage']) == ('before_CLI', 'after_CLI')
elapsed = stopped['wall_epoch_seconds'] - started['wall_epoch_seconds']
assert 0 < elapsed < plan['phase_limit_seconds']
print(f'Campaign deadline interrupted formal 256K after {elapsed:.3f} seconds.')
PY
else
    printf '%s\n' 'No matching formal 256K timeout; inspect the retained terminal status.' >trigger.txt
    exit 0
fi
if grep -qE 'OutOfMemoryError|Segmentation fault|^F[0-9]{4} .*Check failed' "$previous"/rank-*.log; then
    printf '%s\n' 'Engine error requires diagnosis before retry.' >trigger.txt
    exit 76
fi
if [[ -s "$previous/container.id" ]]; then
    [[ $(docker inspect --format '{{.State.Running}}' "$(cat "$previous/container.id")" 2>/dev/null || true) != true ]]
fi

wait_owned_monitors preceding-references.tsv 43200
exec {formal_lock}>"$root/log/xllm-formal-missing-tiers.lock"
flock -w 120 "$formal_lock"
exec {suite_lock}>"$root/log/xllm-v41-eager-trial.queue.lock"
flock -w 120 "$suite_lock"
expected=9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc
read -r measured _ <"$previous/build.sha256"
[[ "$measured" == "$expected" && "$(cat "$candidate/engine.sha256")" == "$expected" ]]
hash_state=$(cat "$candidate/trial-engram-state.path")
[[ "$hash_state" == "$candidate/engram-state."*"/engram_hash_state.bin" && -s "$hash_state" ]]
printf '%s\n' 'Formal 256K timeout confirmed; retrying unchanged 256K workload with a longer client deadline.' >trigger.txt
export XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root"
export TASK18_XLLM_LOCAL_ACL_BENCH=1 TASK18_XLLM_ACL_TRIAL_STAGE="$candidate"
export TASK18_XLLM_ENGRAM_HASH_STATE="$hash_state" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=14400 TASK18_XLLM_RECOVERY_ROOT="$root"
export TASK18_XLLM_RECOVERY_PHASE_SECONDS=28800 TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS=57600
bash "$stage/run_xllm_recovery.sh" "$model" "$pool" "$stage/benchmark.lock" 262144
result=$(cat "$root/log/active-xllm-v41-acl-trial.txt")
[[ "$result" == "$root"/xllm-v41-acl-trial.* && "$result" != "$previous" ]]
printf '%s\n' "$result" >recovery-run.path
