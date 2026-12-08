#!/usr/bin/env bash
set -euo pipefail
umask 077

replay=$(realpath -- "$1")
xllm=$(realpath -- "$2")
deepinfer=$(realpath -- "$3")
old_audit=$(realpath -- "$4")
old_pacing=$(realpath -- "$5")
old_decode=$(realpath -- "$6")
control_audit=$(realpath -- "$7")
helper=$(realpath -- "$8")
model=$(realpath -- "$9")
pool=$(realpath -- "${10}")
legacy=$(realpath -- "${11}")
base=$(dirname -- "$replay")
cd "$replay"
exec {guard}>rebind.lock
flock -n "$guard"
test ! -e rebound-dependents.json
kill -0 "$(cat replay.pid)"
test ! -s replay.exit && test -s "$old_audit/collect.exit" && test -s "$old_pacing/pacing.exit" && test -s "$old_decode/pair.exit"
(cd -- "$old_pacing" && sha256sum --check --strict --quiet pacing-inputs.sha256)

audit=$(mktemp -d "$base/task-18-xllm-complete-headroom-audit.XXXXXX")
pacing=$(mktemp -d "$base/task-18-deepinfer-any2-after-headroom.XXXXXX")
decode=$(mktemp -d "$base/task-18-xllm-cold32-opportunity-after-headroom.XXXXXX")
cp -a "$old_audit/collect.sh" "$old_audit/audit_native_four_tier_receipts.py" "$audit/"
cp -a "$old_pacing/arm" "$old_pacing/pacing-inputs.sha256" \
    "$old_pacing/run_deepinfer_any2_after_main_replays.sh" "$old_pacing/audit_native_four_tier_receipts.py" "$pacing/"
(cd -- "$pacing" && sha256sum --check --strict --quiet pacing-inputs.sha256)
cp -a "$old_decode/queue_cold32_decode_opportunity_pair.sh" "$decode/"
printf '%s\n' "1e4fbaf81e3d417502ba219ca28369ca471a8e393fc2a07673b7291c7a89d3a4  $decode/queue_cold32_decode_opportunity_pair.sh" |
    sha256sum --check --strict --quiet

nohup bash "$audit/collect.sh" "$xllm" "$replay" "$audit" "$helper" >"$audit/collect.log" 2>&1 </dev/null &
audit_pid=$!
printf '%s\n' "$audit_pid" >"$audit/collect.pid"
nohup bash "$pacing/run_deepinfer_any2_after_main_replays.sh" \
    "$pacing" "$deepinfer" "$replay" "$model" "$pool" "$legacy" "$control_audit" "$helper" \
    >"$pacing/pacing-controller.log" 2>&1 </dev/null &
pacing_pid=$!
printf '%s\n' "$pacing_pid" >"$pacing/pacing.pid"
nohup bash "$decode/queue_cold32_decode_opportunity_pair.sh" \
    "$decode" "$xllm" "$replay" "$pacing" "$model" "$pool" "$legacy" \
    "$audit/audit_native_four_tier_receipts.py" "$helper" >"$decode/pair.log" 2>&1 </dev/null &
decode_pid=$!
printf '%s\n' "$decode_pid" >"$decode/pair.pid"
kill -0 "$audit_pid" "$pacing_pid" "$decode_pid"

python3 -B - "$audit" "$audit_pid" "$pacing" "$pacing_pid" "$decode" "$decode_pid" <<'PY'
import json
from pathlib import Path
import sys

args = sys.argv[1:]
names = ("audit", "deepinfer_any2", "xllm_decode32")
rows = {name: {"root": args[i], "pid": int(args[i + 1])} for i, name in zip(range(0, len(args), 2), names)}
out = Path("rebound-dependents.json.next")
out.write_text(json.dumps(rows, indent=2) + "\n")
out.replace("rebound-dependents.json")
print(json.dumps(rows))
PY
