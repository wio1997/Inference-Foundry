#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
baseline=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
peer=$7
peer_bundle=$8
cd "$stage"
sha256sum --check --quiet preparation.sha256
exec {queue_guard}>queue.lock
flock -n "$queue_guard"
finish() { local rc=$?; printf '%s\n' "$rc" >queue.exit.next; mv -f -- queue.exit.next queue.exit; }
trap finish EXIT
trap 'exit 143' TERM

# The parent PID and start tick are frozen at queue creation, so a
# recycled PID does not keep this queue waiting or impersonate a running job.
python3 -B - prior-jobs.json <<'PY'
import json, sys, time
from pathlib import Path

jobs = json.loads(Path(sys.argv[1]).read_bytes())
deadline = time.monotonic() + 57600


def running(job):
    proc = Path('/proc') / str(job['pid'])
    try:
        stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        return stat[0] != 'Z' and stat[19] == job['start_tick']
    except FileNotFoundError:
        return False


while any(running(job) for job in jobs):
    if time.monotonic() >= deadline:
        raise SystemExit(73)
    time.sleep(45)
PY

payload=$(mktemp -d "$stage/runtime.XXXXXX")
ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 "$peer" bash -s -- "$peer_bundle" <<'TRANSFER' | tar -xf - -C "$payload"
set -euo pipefail
cd -- "$1"
sha256sum --check --quiet runtime.sha256
nice -n 16 tar -cf - runtime.sha256 xllm csa2_attention.py grouped-launch.sh run-xllm-grouped-recovery.sh verify_grouped_qli_run.py native-build
TRANSFER
(cd "$payload" && sha256sum --check --quiet runtime.sha256)
expected_engine=a401cad22a868e2cb74a254b771487644f8ba435f54760beef63b40d14cd55ec
[[ $(sha256sum "$payload/xllm" | cut -d ' ' -f 1) == "$expected_engine" ]]
engine=$(cat "$baseline/engine.sha256")
[[ "$engine" == 9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc ]]
hash_state=$(cat "$baseline/trial-engram-state.path")
[[ "$hash_state" == "$baseline/engram-state."*"/engram_hash_state.bin" && -s "$hash_state" ]]

cp -p "$payload/run-xllm-grouped-recovery.sh" "$stage/"
bash -n "$stage/run-xllm-grouped-recovery.sh"
export XLLM_RUNTIME_PROFILE=current TASK18_XLLM_LOCAL_SMOKE_STAGE="$root"
export TASK18_XLLM_LOCAL_ACL_BENCH=1 TASK18_XLLM_ACL_TRIAL_STAGE="$baseline"
export TASK18_XLLM_ENGRAM_HASH_STATE="$hash_state" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=14400 TASK18_XLLM_RECOVERY_ROOT="$root"
export TASK18_XLLM_RECOVERY_PHASE_SECONDS=10800 TASK18_XLLM_RECOVERY_CAMPAIGN_SECONDS=43200
export TASK18_XLLM_GROUPED_QLI_RUNTIME="$payload" TASK18_XLLM_GROUPED_QLI_ARM=int8
unset TASK18_XLLM_SELECTED_KEY_PREFILL_OVERLAY TASK18_XLLM_CSA2_QUERY_TILE_OVERLAY
bash "$stage/run-xllm-grouped-recovery.sh" "$model" "$pool" "$stage/benchmark.lock" 32768 65536 131072 262144
