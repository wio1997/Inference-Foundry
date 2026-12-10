#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
analysis=$(realpath -e "$3")
helpers=$(realpath -e "$4")
pool=$(realpath -e "$5")
legacy=$(realpath -e "$6")
recipe=$(realpath -e "$7")
prior_job=${8:-}
calibration=${9:-}
export PYTHONPATH="$helpers"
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
    9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70 "$recipe/check_ready.py" \
    520072f21a69d7df0764c1762597273189ac649d0203ae4c565d30582b926208 "$recipe/deployment/sglang-docker.json" \
    | sha256sum --check --strict --quiet

printf 'waiting-for-calibrated-placement\n' >trial.phase
pid=$(cat "$analysis/run.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$analysis/run.exit" ]]; do
    ps -p "$pid" -o args= | grep -Fq "$analysis/" || [[ -s "$analysis/run.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
[[ $(cat "$analysis/run.exit") == 0 ]]
(cd "$analysis" && sha256sum --check --strict --quiet outputs.sha256)

printf 'staging-placement-and-control\n' >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
arms=(candidate control)
args=()
if [[ -n "$prior_job" ]]; then
    prior_job=$(realpath -e -- "$prior_job")
    [[ $(cat "$prior_job/trial.exit") == 0 ]]
    control=$(realpath -e -- "$(cat "$prior_job/control.path")")
    args+=(--prior-job "$prior_job")
    arms=(candidate)
else
    control=$(mktemp -d "$job/control.XXXXXX")
fi
if [[ -n "$calibration" ]]; then
    args+=(--calibration "$(realpath -e -- "$calibration")")
fi
printf '%s\n' "$candidate" >candidate.path
printf '%s\n' "$control" >control.path
python3 -B qualify_fuseep_placement_pair.py stage "$reference" "$candidate" "$control" "$analysis" "${args[@]}" >launch-contrast.json
if [[ -n "$prior_job" ]]; then
    cp -p "$prior_job/control-qualified-sqlite.json" control-qualified-sqlite.json
fi
for arm in "${arms[@]}"; do
    stage=$(cat "$arm.path")
    printf 'running-%s-cold128\n' "$arm" >trial.phase
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$reference/smoke-reference" \
        "$pool" "$legacy" "$recipe" "" 131072 >"$arm.log" 2>&1
    [[ $(cat "$stage/formal.exit") == 0 ]]
    cmp -- "$reference/fixed-answer-131072.json" "$stage/fixed-answer-131072.json"
    accepted=$(find "$stage/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
    python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
        --reference-tools "$stage/runtime" --profiles 131072 >"$arm-qualified-sqlite.json.next"
    mv -- "$arm-qualified-sqlite.json.next" "$arm-qualified-sqlite.json"
done
python3 -B qualify_fuseep_placement_pair.py compare "$job" >paired-placements.json.next
mv -- paired-placements.json.next paired-placements.json
printf 'cold128-formal-placement-pair-qualified\n' >trial.phase
