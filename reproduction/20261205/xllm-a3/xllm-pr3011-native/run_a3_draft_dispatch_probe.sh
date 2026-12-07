#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Probe stage required}")
pool=$(realpath -- "${2:?Shared device lock directory required}")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "${3:?Legacy device lock directory required}")
first=${4:?First physical device required}
second=${5:?Second physical device required}
[[ "$first" =~ ^[0-7]$ && "$second" =~ ^[0-7]$ && "$first" -lt "$second" ]]
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
cd "$stage"
source ./acquire_910c_node.sh
exec {lock_fd}>probe.lock
flock -n "$lock_fd"
[[ ! -e probe.exit ]]
finish() { local status=$?; printf '%s\n' "$status" >probe.exit.next; mv -- probe.exit.next probe.exit; }
trap finish EXIT
sha256sum --strict --quiet -c inputs.sha256
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]

logical=("$((first * 2))" "$((first * 2 + 1))" "$((second * 2))" "$((second * 2 + 1))")
visible=$(IFS=,; printf '%s' "${logical[*]}")
name="task18-xllm-pr3011-draft-${stage##*.}"
mkdir -p ascend
probe() (
    acquire_910c_node "$pool" "$stage/npu-first.txt" 0 physical-device "$first" || return 73
    acquire_910c_node "$pool" "$stage/npu-second.txt" 0 physical-device "$second" || return 73
    printf 'physical %s,%s / logical %s\n' "$first" "$second" "$visible" >selection.txt
    cleanup() {
        if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}}' "$name" 2>/dev/null || true) == "$name" ]]; then
            docker stop --time 10 "$name" >/dev/null || true
        fi
    }
    trap cleanup EXIT
    timeout --kill-after=20 320 docker run --rm --name "$name" --runtime ascend \
        --network host --cpus 8 --memory 32g --security-opt seccomp=unconfined --ulimit memlock=-1 \
        --label task=TASK-18 --label "task18.run=$name" -e "ASCEND_VISIBLE_DEVICES=$visible" \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e HCCL_BUFFSIZE=256 -e HCCL_CONNECT_TIMEOUT=120 \
        -e HCCL_EXEC_TIMEOUT=120 -e ASCEND_PROCESS_LOG_PATH=/work/ascend -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$stage:/work" -w /work --entrypoint /bin/bash "$image" -lc '
            set -eo pipefail
            source /usr/local/Ascend/cann/set_env.sh
            test "$CANN_VERSION" = 9.3.0
            python_site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
            export LD_LIBRARY_PATH="$python_site/torch/lib:$python_site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export ASCEND_CUSTOM_OPP_PATH="/work/xllm_kernel/ascendc_opp/xllm_kernel${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
            export PYTHONPATH="/work${PYTHONPATH:+:$PYTHONPATH}"
            python3 -B -c "import torch, torch_npu; assert torch.npu.device_count() == 4"
            exec python3 -B -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 probe_a3_draft_dispatch.py
        ' >probe.jsonl 2>probe.log
)

deadline=$((SECONDS + 600))
while :; do
    status=0
    probe || status=$?
    if ((status != 73)) || [[ -e selection.txt ]]; then exit "$status"; fi
    ((SECONDS < deadline)) || exit 73
    sleep 20
done
