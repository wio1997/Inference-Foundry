#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
previous=$(realpath -e "$2")
pool=$(realpath -e "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$4")
cd "$job"
exec {guard}>merge-probe.lock
flock -n "$guard"
finish() { local r=$?; printf '%s\n' "$r" >probe.exit.next; mv -- probe.exit.next probe.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum -c --strict --quiet inputs.sha256
printf '%s\n' waiting-guarded-cold256 >probe.phase
until [[ -s "$previous/trial.exit" ]]; do
    kill -0 "$(cat "$previous/trial.pid")" 2>/dev/null || [[ -s "$previous/trial.exit" ]] || exit 76
    sleep 25
done
[[ $(cat "$previous/trial.exit") == 0 && -s "$previous/native-cold256-sqlite.json" ]] || exit 77
run=$(realpath -e -- "$(cat "$previous/active-run.path")")
root=${run%/deepinfer-pr285/*}
provider=$(realpath -e -- "$(cat "$root/log/active-deepinfer-pr285-provider-binding-build.txt")")
[[ "$provider" == "$root/deepinfer-pr285/operator-build."* ]]
(cd "$provider" && sha256sum -c --strict --quiet operator-archives.sha256)
cp -p -- "$previous/attention_prefill_packed.py" original.py
python3 -B prepare_deepinfer_packed_prefill_fused_merge.py original.py candidate.py
printf '%s\n' acquiring-first-physical-card >probe.phase
source "$root/acquire_910c_node.sh"
acquire_910c_node "$pool" "$job/npu-before.txt" 1200 physical-device 0

image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf '%s\n' running-packed-prefill-fused-merge >probe.phase
timeout --kill-after=15 480 docker run --rm --runtime ascend --network none --cpus 4 --memory 12g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 --label "task18.run=${job##*/}" \
    -e ASCEND_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e DEEPINFER_ACCELERATOR=ascend -e DEEPINFER_ASCEND_DEVICE=910c -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/probe:/provider:/deepinfer-source -e TRITON_CACHE_DIR=/probe/triton \
    -v "$job:/probe" -v "$provider:/provider:ro" -v "$previous/packed-source:/deepinfer-source:ro" \
    --entrypoint /bin/bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.1/set_env.sh
        vendor=/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
        export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        libraries=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(\":\".join(str(Path(find_spec(n).origin).parent / \"lib\") for n in (\"torch\", \"torch_npu\")))")
        export LD_LIBRARY_PATH="$vendor/op_api/lib:$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        cd /probe
        exec python3 -Bu probe_deepinfer_packed_prefill_fused_merge.py
    ' >probe-receipt.json 2>probe.log
printf '%s\n' complete >probe.phase
