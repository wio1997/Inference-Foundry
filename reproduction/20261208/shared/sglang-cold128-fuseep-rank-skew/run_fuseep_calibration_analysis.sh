#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
calibration=$(realpath -e "$2")
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

printf 'waiting-for-expert-calibration\n' >run.phase
pid=$(cat "$calibration/run.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$calibration/run.exit" ]]; do
    ps -p "$pid" -o args= | grep -Fq "$calibration/" || [[ -s "$calibration/run.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 20
done
[[ $(cat "$calibration/run.exit") == 0 ]]
sha256sum --check --strict --quiet "$calibration/rank-receipts.sha256"
stage=$(realpath -e -- "$(cat "$calibration/candidate.path")")
printf 'reconciling-expert-calibration\n' >run.phase
python3 -B summarize_fuseep_calibration.py "$stage/runtime/fuseep-rank-skew" >calibration-receipts.json
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf 'computing-deepinfer-placement-on-cpu\n' >run.phase
timeout --kill-after=15 300 docker run --rm --runtime runc --network none \
    --name "task18-fuseep-calibration-cpu-${job##*.}" --label task=TASK-18 --cpus=2 --memory=4g \
    -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 \
    -v "$job:/work" --entrypoint python3 "$image" \
    -B /work/clone3_compat_exec.py python3 -B /work/evaluate_deepinfer_expert_placement.py \
    /work/placement.json /work/calibration-receipts.json /work/policy.py /work/candidate-placement.json \
    >placement-evaluation.json 2>placement.log
sha256sum calibration-receipts.json candidate-placement.json placement-evaluation.json >outputs.sha256
printf 'deepinfer-placement-candidate-computed\n' >run.phase
