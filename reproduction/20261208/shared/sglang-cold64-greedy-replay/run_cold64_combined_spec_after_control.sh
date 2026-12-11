#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
prior=$(realpath -e "$2")
control=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
tools=$(realpath -e "$7")
cd "$job"
exec {guard}>queue.lock
flock -n "$guard"
[[ ! -e queue.exit && ! -e trial.exit ]]

finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS
printf 'waiting-for-spec-counter-control\n' >queue.phase

pid=$(cat "$prior/trial.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$prior/trial.exit" ]]; do
    ps -p "$pid" -o args= | grep -Fq "$prior/" || [[ -s "$prior/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
[[ $(cat "$prior/trial.exit") == 0 ]]
prior_stage=$(realpath -e "$(cat "$prior/candidate.path")")
mapfile -t accepted < <(find "$prior_stage/runtime/results/sglang" -name accepted_phases.json -type f)
[[ ${#accepted[@]} == 1 ]]
python3 -B audit_cold64_spec_metrics.py "${accepted[0]}" "$tools" >control-spec-counters.json.next
mv -- control-spec-counters.json.next control-spec-counters.json

printf 'running-combined-fp32-counters\n' >queue.phase
TASK18_SPEC_DIAGNOSTIC_MODE=fp32-draft-and-verify bash "$job/run_graph_query_readback.sh" \
    "$job" "$control" "$pool" "$legacy" "$recipe" \
    4d27f791eacbb1ff3ddc570f3d1f1b3ed6faf0618587bca7f698eafbd6998714 \
    b966a92732d57f407cc6f7df27181e2fb0eb7f6e026c30743bad11fefd8487ae \
    a269fbec592f645ea90eb25b63061c68f66d1f8f548568617221bfb48d0d15b9 \
    reference-repeat >diagnostic-controller.log 2>&1 &
child=$!
printf '%s\n' "$child" >trial.pid
trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; exit 143' TERM
wait "$child"
trap 'exit 143' TERM
candidate=$(realpath -e "$(cat candidate.path)")
mapfile -t accepted < <(find "$candidate/runtime/results/sglang" -name accepted_phases.json -type f)
[[ ${#accepted[@]} == 1 ]]
python3 -B audit_cold64_spec_metrics.py "${accepted[0]}" "$tools" >candidate-spec-counters.json.next
mv -- candidate-spec-counters.json.next candidate-spec-counters.json
printf 'combined-fp32-counters-verified\n' >queue.phase
