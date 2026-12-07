#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pair=$(realpath -- "$2")
tools=$(realpath -- "$3")
cd "$stage"
exec {guard}>audit.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >audit.exit.next; mv -- audit.exit.next audit.exit; }
trap finish EXIT
trap 'exit 143' TERM
exec {pair_guard}<"$pair/pair.lock"
flock -s -w 135000 "$pair_guard"
test "$(cat "$pair/pair.exit")" = 0
exec {pair_guard}<&-
for setting in 0 1; do
    run=$(realpath -- "$(cat "$pair/arm-$setting.path")")
    python3 -B audit_deepinfer_merge_model_pair.py audit "$run" "$tools" --input-tokens 65536 >"arm-$setting.json.next"
    mv -- "arm-$setting.json.next" "arm-$setting.json"
done
python3 - <<'PY'
import json
from pathlib import Path

arms = [json.loads(Path(f"arm-{setting}.json").read_bytes()) for setting in (0, 1)]
assert arms[0]["measurement_scope"] == arms[1]["measurement_scope"]
for section in ("warmup", "formal"):
    left, right = [arm["phases"][section]["client"] for arm in arms]
    assert left["valid_requests"] == right["valid_requests"]
    assert left["output_tokens_per_request"] == right["output_tokens_per_request"] == 1024
print(json.dumps({"measurement_scope": arms[0]["measurement_scope"],
                  "tps": [arm["phases"]["formal"]["client"]["output_tokens_per_s"] for arm in arms],
                  "latency_ms": [arm["phases"]["formal"]["latency_ms"] for arm in arms]}, indent=2))
PY
