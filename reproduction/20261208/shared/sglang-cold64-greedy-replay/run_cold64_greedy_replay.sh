#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
previous=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
probe_args=("${@:7}")
case "${probe_args[*]}" in
    ""|--target-only) ;;
    *) exit 64 ;;
esac
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
printf 'waiting-for-cold128-diagnostic-release\n' >trial.phase
deadline=$((SECONDS + 3600))
until [[ -s "$previous/run.exit" ]]; do
    pid=$(cat "$previous/run.pid")
    ps -p "$pid" -o args= | grep -Fq "$previous/" || [[ -s "$previous/run.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
previous_stage=$(realpath -e -- "$(cat "$previous/candidate.path")")
[[ $previous_stage == "$previous/diagnostic."* && $(cat "$previous_stage/formal.exit") == 0 ]]
printf 'staging-cold64-greedy-replay\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B stage_cold64_greedy_replay.py "$control" "$candidate" "${probe_args[@]}" >launch-contrast.json
if [[ "${probe_args[*]}" == --target-only ]]; then
    python3 -B prepare_target_only_ready.py "$recipe" "$job/target-only-recipe"
    recipe="$job/target-only-recipe"
fi
printf 'running-cold64-greedy-replay\n' >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >diagnostic.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
printf 'cold64-greedy-replay-verified\n' >trial.phase
