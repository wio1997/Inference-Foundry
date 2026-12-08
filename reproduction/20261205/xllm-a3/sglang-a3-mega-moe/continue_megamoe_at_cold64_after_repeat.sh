#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
first=$(realpath -- "$2")
repeat=$(realpath -- "$3")
assets=$(realpath -- "$4")
model=$(realpath -- "$5")
pool=$(realpath -- "$6")
legacy=$(realpath -- "$7")
seed=$(realpath -- "$8")
cd "$job"
exec {guard}>continuation.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >continuation.exit.next
    mv -f -- continuation.exit.next continuation.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-reversed-cold32-pair\n' >continuation.phase
pid=$(cat "$repeat/queue.pid")
deadline=$((SECONDS+7200))
until [[ -s "$repeat/pair.exit" ]]; do
    kill -0 "$pid" || [[ -s "$repeat/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$repeat/pair.exit") == 0 ]]
if [[ -d "$first" ]]; then
    [[ $(cat "$first/pair.exit") == 0 ]]
fi
python3 -B - "$first" "$repeat" <<'PY' >direction-check.json
import json
from pathlib import Path
import sys

results = []
for path in map(Path, sys.argv[1:]):
    if path.is_file():
        prior = json.loads(path.read_bytes())
        w = prior["workload"]
        assert (w["input_tokens"], w["output_tokens"], w["formal_requests"], w["concurrency"]) == (32768, 1024, 32, 16)
        q = prior["formal_fixed_answer_quality_per_arm"]
        assert (q["exact_outputs"], q["exact_positive_controls"]) == (16, 2)
        results.append({
            "control": prior["native"]["output_tps"],
            "candidate": prior["scoped_mega_moe"]["output_tps"],
        })
        continue
    scores = {}
    for role in ("control", "candidate"):
        arm = Path((path / f"{role}.path").read_text().strip())
        proof = json.loads((arm / "independent-cold32.json").read_bytes())
        p, = (p for p in proof["phases"] if p["phase"] == "formal")
        assert (p["input_tokens"], p["valid_requests"], p["peak_client_concurrency"],
                p["output_tokens_per_request"]) == (32768, 32, 16, 1024)
        assert not p["steady_activity"]["observed_activity"]
        quality = json.loads((arm / "fixed-answer-32768.json").read_bytes())
        assert (len(quality["cases"]), len(quality["short_controls"])) == (16, 2)
        assert all(row["exact_rendered_answer"] for row in quality["cases"] + quality["short_controls"])
        scores[role] = p["output_tokens_per_s"]
    results.append(scores)
qualified = all(row["candidate"] > row["control"] for row in results)
print(json.dumps({"same_direction_in_both_cold32_pairs": qualified, "pairs_by_run_order": results}, indent=2))
PY
if ! python3 -B -c 'import json; raise SystemExit(not json.load(open("direction-check.json"))["same_direction_in_both_cold32_pairs"])'; then
    printf 'cold32-direction-not-reproduced-skip-cold64\n' >continuation.phase
    exit 0
fi

printf 'starting-matched-cold64-provider-pair\n' >continuation.phase
TASK18_MEGA_MOE_ARM_ORDER=native-first TASK18_MEGA_MOE_PROFILE=65536 TASK18_MHC_POST_HOST_SEED="$seed" \
    bash queue_target_verify_graph_pair.sh "$job" "$assets" "$model" "$pool" "$legacy" >queue.log 2>&1 &
runner=$!
printf '%s\n' "$runner" >queue.pid
wait "$runner"
printf 'cold64-provider-pair-complete\n' >continuation.phase
