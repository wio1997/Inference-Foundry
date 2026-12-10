#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
previous=$(realpath -e -- "$2")
baseline=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$5")
cd "$job"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

source_tree="$baseline/arm/packed-source"
python3 -B prepare_unfiltered_a3_sampler.py "$source_tree/deepinfer/model_executor/layers/tilelang_ops/asc910c/fused_sample.py" unfiltered_sampler.py
printf '%s\n' waiting-cold128-control-trace-release >probe.phase
pid=$(cat "$previous/trace.pid")
deadline=$((SECONDS + 3600))
until [[ -s "$previous/trace.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$previous/trace.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
prior=$(realpath -e -- "$(cat "$previous/arm/active-run.path")")
case $(cat "$previous/trace.exit") in
    0) ;;
    1) grep -Fq 'Connection reset by peer' "$previous/diagnostic.log"
       test -s "$prior/aisbench/formal_131072_validated.json" ;;
    *) exit 77 ;;
esac
[[ -z $(docker ps --filter "name=task18-deepinfer285-${prior##*.}" --format '{{.Names}}') ]]
root=${prior%/deepinfer-pr285/*}
[[ "$prior" == "$root/deepinfer-pr285/single-run."* ]]
source "$root/acquire_910c_node.sh"
acquire_910c_node "$pool" "$job/npu-before.txt" 1200 physical-device 0

image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf '%s\n' running-unfiltered-a3-sampler >probe.phase
timeout --kill-after=15 480 docker run --rm --name "task18-unfiltered-sampler-${job##*.}" \
    --runtime ascend --network none --cpus 4 --memory 12g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 --label "task18.run=${job##*/}" \
    -e ASCEND_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e DEEPINFER_ACCELERATOR=ascend -e DEEPINFER_ASCEND_DEVICE=910c -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/probe:/deepinfer-source -e TRITON_CACHE_DIR=/probe/triton \
    -v "$job:/probe" -v "$source_tree:/deepinfer-source:ro" \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.1/set_env.sh
        cd /probe
        exec python3 -Bu probe_unfiltered_a3_sampler.py
    ' >probe-records.jsonl 2>probe.log
printf '%s\n' complete >probe.phase
