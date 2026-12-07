#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "${1:?DeepInfer task root required}")
stage=$(realpath -- "${2:?Prepared geometry pair required}")
model=$(realpath -- "${3:?Pinned model directory required}")
pool=$(realpath -- "${4:?Shared device lock directory required}")
legacy=$(realpath -- "${5:?Legacy device lock directory required}")
quality=$(realpath -- "${6:?Fixed-answer comparison stage required}")
length=${7:?Long input length required}
[[ "$length" == 131072 || "$length" == 262144 ]]
cd "$stage"
sha256sum --strict --quiet -c pair-input.sha256
printf 'waiting-quality\n' >queue.phase
deadline=$((SECONDS + 64800))
until [[ -s "$quality/quality.exit" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
exec {guard}<"$root/log/deepinfer-head32-quality.lock"
flock -s -w 64800 "$guard"
test "$(cat "$quality/quality.exit")" = 0
python3 -B - "$quality/quality-comparison.json" <<'PY'
import json
from pathlib import Path
import sys

result = json.loads(Path(sys.argv[1]).read_text())
assert result["cases"] == 16
assert result["original_short_controls_correct"] == result["geometry_128_short_controls_correct"] == 2
assert result["geometry_128_correct"] >= result["original_correct"] > 0
PY
exec {guard}<&-

printf 'running-cold-pair\n' >queue.phase
bash run_deepinfer_packed_geometry_pair.sh "$root" "$stage" "$model" "$pool" "$legacy" "$length"
for arm in original geometry-128; do
    run=$(realpath -- "$(cat "$arm.path")")
    expected=$(awk '$2 == "attention_prefill_packed.py" {print $1}' "$arm/packed-overlay.sha256")
    python3 -B audit_deepinfer_merge_model_pair.py audit "$run" "$root/aisbench-tools" \
        --input-tokens "$length" --expected-source-sha256 "$expected" >"$arm-independent.json.next"
    mv "$arm-independent.json.next" "$arm-independent.json"
done
python3 -B - "$length" <<'PY' >comparison.json.next
import json
from pathlib import Path
import sys

control, candidate = (json.loads(Path(f"{arm}-independent.json").read_text())
                      for arm in ("original", "geometry-128"))
assert control["measurement_scope"] == candidate["measurement_scope"]
assert control["prefill_source_sha256"] != candidate["prefill_source_sha256"]
left, right = (arm["phases"]["formal"] for arm in (control, candidate))
a, b = (phase["client"]["output_tokens_per_s"] for phase in (left, right))
print(json.dumps({"input_tokens": int(sys.argv[1]), "control_tps": a, "candidate_tps": b,
                  "change_percent": 100 * (b / a - 1), "control_latency_ms": left["latency_ms"],
                  "candidate_latency_ms": right["latency_ms"]}, indent=2))
PY
mv comparison.json.next comparison.json
