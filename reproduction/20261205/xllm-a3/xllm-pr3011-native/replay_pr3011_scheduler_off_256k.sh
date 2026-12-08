#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
previous=$(realpath -- "$3")
base_seed=$(realpath -- "$4")
original=$(realpath -- "$5")
model=$(realpath -- "$6")
pool=$(realpath -- "$7")
legacy=$(realpath -- "$8")
engram=$(realpath -- "$9")
[[ "$stage" == "$root"/pr3011-cold-tier.* && "$previous" == "$root"/pr3011-cold-tier.* && "$base_seed" == "$root"/pr3011-cold-tier.* ]]
cd -- "$stage"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet reseed-inputs.sha256
pid=$(cat "$previous/queue.pid")
deadline=$((SECONDS + 7200))
printf 'waiting-for-existing-control\n' >queue.phase
while [[ ! -s "$previous/queue.exit" ]]; do
    kill -0 "$pid"
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
prior_run=$(realpath -- "$(cat "$previous/run.path")")
[[ "$prior_run" == "$root"/xllm-a3-pr3011-run.* ]]
[[ $(docker inspect --format '{{.State.Running}}' "$(cat "$prior_run/container.id")" 2>/dev/null || true) != true ]]
if [[ $(cat "$previous/queue.exit") == 0 ]] && python3 -B - "$prior_run" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
formal = run / "aisbench/formal_262144_validated.json"
quality = run / "fixed-answer-262144.json"
if not formal.is_file() or not quality.is_file():
    sys.exit(1)
score, answers = (json.loads(path.read_bytes()) for path in (formal, quality))
req = score["request"]
valid = (score["steady_activity_passed"] and not score["changed_compile_artifacts"]
         and score["xllm_counters"]["zero_prefix_hits_with_expected_admissions"]
         and req["exact_actual_inputs_match_shared_dataset"]
         and (req["input_tokens"], req["successful"], req["output_tokens"], req["max_concurrency"]) == (262144, 32, 1024, 16)
         and (len(answers["cases"]), len(answers["short_controls"])) == (16, 2)
         and all(row["exact_rendered_answer"] for group in ("cases", "short_controls") for row in answers[group]))
sys.exit(0 if valid else 1)
PY
then
    printf 'existing-control-qualified\n' >queue.phase
    exit 0
fi
(
    cd -- "$previous"
    sha256sum --check --strict --quiet inputs.sha256
)
cp -a --reflink=auto "$previous"/{deepseek_v41.py,engine-build.json,inputs.sha256,prepare_pr3011_scheduler_runner.py,run_pr3011_decode_control_after_trial.sh,run_pr3011_decode_opportunity_tier.sh,run_xllm_aisbench.py,xllm} "$stage/"
cp -a --reflink=auto "$base_seed"/{runtime,stage_triton_warmup_seed.py} "$stage/"
python3 -B seal_completed_triton_cache.py --scheduler-off "$prior_run" runtime triton-seed >seed-receipt.json
printf 'starting-fresh-scheduler-off\n' >queue.phase
bash run_pr3011_decode_opportunity_tier.sh "$root" "$stage" "$original" "$model" "$pool" "$legacy" "$engram" "$stage" 262144 0
