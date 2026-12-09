#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
previous=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$5")
cd -- "$job"
exec {guard}>index-fusion-probe.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >index-fusion-probe.exit.next
    mv -f -- index-fusion-probe.exit.next index-fusion-probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict upload.sha256
[[ $(cat "$reference/pacing.exit") == 0 ]]
baseline=$(realpath -e -- "$(cat "$reference/arm/active-run.path")")
root=${baseline%/deepinfer-pr285/*}
provider=$(realpath -e -- "$(cat "$root/log/active-deepinfer-pr285-provider-binding-build.txt")")
[[ "$provider" == "$root/deepinfer-pr285/operator-build."* ]]
(cd "$provider" && sha256sum --check --strict --quiet operator-archives.sha256)
packed_source="$reference/arm/packed-source"
cp -p -- "$packed_source/deepinfer/ascend_910c/ops/attention_prefill_packed.py" original.py
python3 -B prepare_deepinfer_packed_index_fusion.py original.py candidate.py >patch-evidence.json

printf 'waiting-for-sglang-cold32-coordination\n' >index-fusion-probe.phase
pid=$(cat "$previous/queue.pid")
deadline=$((SECONDS+21600))
until [[ -s "$previous/queue.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$previous/queue.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$previous/queue.exit") == 0 ]] || exit 77
source "$root/acquire_910c_node.sh"
acquire_910c_node "$pool" "$job/npu-before.txt" 1200 physical-device 0

image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf 'running-packed-index-fusion-device-probe\n' >index-fusion-probe.phase
timeout --kill-after=15 720 docker run --rm --runtime ascend --network none --cpus 4 --memory 12g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label "task18.run=${job##*/}" \
    -e ASCEND_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e DEEPINFER_ACCELERATOR=ascend -e DEEPINFER_ASCEND_DEVICE=910c \
    -e TRITON_CACHE_DIR=/probe/triton-cache -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/probe:/provider:/deepinfer-source \
    -v "$job:/probe" -v "$provider:/provider:ro" -v "$packed_source:/deepinfer-source:ro" \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.1/set_env.sh
        vendor=/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        libraries=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(\":\".join(str(Path(find_spec(n).origin).parent / \"lib\") for n in (\"torch\", \"torch_npu\")))")
        export LD_LIBRARY_PATH="$vendor/op_api/lib:$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        cd /probe
        exec python3 -Bu probe_packed_index_fusion.py
    ' >index-fusion-probe-receipt.json 2>index-fusion-probe.log
printf 'packed-index-fusion-device-probe-completed\n' >index-fusion-probe.phase
