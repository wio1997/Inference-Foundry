#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
preceding=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
base=$(realpath -e "$7")
trace_args=("${@:8}")
case "${trace_args[*]}" in
    ""|--sublayers|"--sublayers --attention"|"--sublayers --attention --aligned-attention") ;;
    "--sublayers --attention --aligned-attention --deterministic-collectives") ;;
    "--sublayers --attention --aligned-attention --deterministic-collectives --row-reduce-scatter") ;;
    "--sublayers --attention --aligned-attention --row-reduce-scatter --aicpu-row-group") ;;
    "--sublayers --attention --aligned-attention --aicpu-row-group --aicpu-row-all-reduce") ;;
    *) exit 64 ;;
esac
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS
printf '%s  %s\n' \
    45b166691255df30141c4bb0e3cbe5414681ec0632d2befe42f1078dabfab44f "$recipe/check_ready.py" \
    520072f21a69d7df0764c1762597273189ac649d0203ae4c565d30582b926208 "$recipe/deployment/sglang-docker.json" \
    | sha256sum --check --strict --quiet
printf 'waiting-for-formal-remap-release\n' >trial.phase
pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$preceding/trial.exit" ]]; do
    ps -p "$pid" -o args= | grep -Fq "$preceding/" || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
[[ $(cat "$preceding/trial.exit") == 0 ]]
printf 'staging-target-only-layer-replay\n' >trial.phase
stage=$(mktemp -d "$job/diagnostic.XXXXXX")
printf '%s\n' "$stage" >candidate.path
PYTHONPATH="$(dirname "$reference")" python3 -B stage_cold64_layer_replay.py "$reference" "$base" "$stage" "${trace_args[@]}" >launch-contrast.json
printf 'running-target-only-layer-replay\n' >trial.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
    "$pool" "$legacy" "$recipe" "" 65536 >diagnostic.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-65536.json" "$stage/fixed-answer-65536.json"
summary_args=()
case "${trace_args[*]}" in
    --sublayers) summary_args=(--require-sublayers) ;;
    "--sublayers --attention") summary_args=(--require-sublayers --require-attention --window-details) ;;
    "--sublayers --attention --aligned-attention"|"--sublayers --attention --aligned-attention --deterministic-collectives"|"--sublayers --attention --aligned-attention --aicpu-row-group --aicpu-row-all-reduce")
        summary_args=(--require-sublayers --require-aligned-attention --window-details)
        ;;
    "--sublayers --attention --aligned-attention --deterministic-collectives --row-reduce-scatter"|"--sublayers --attention --aligned-attention --row-reduce-scatter --aicpu-row-group")
        summary_args=(--require-sublayers --require-row-reduce-scatter --window-details)
        ;;
esac
python3 -B summarize_cold64_layer_replay.py "$stage/runtime/greedy-replay" "${summary_args[@]}" >layer-replay.json
if [[ " ${trace_args[*]} " == *" --aicpu-row-group "* ]]; then
    [[ $(grep -c 'TASK18_HC_AICPU_ROW_GROUP rank=' "$stage/runtime/baseline/sglang/server.log") == 16 ]]
fi
printf 'cold64-layer-replay-verified\n' >trial.phase
