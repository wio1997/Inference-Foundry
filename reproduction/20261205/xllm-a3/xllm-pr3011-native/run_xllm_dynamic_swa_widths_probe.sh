#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e "$1")
helper=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
physical=$5
[[ $physical =~ ^[0-7]$ ]]
cd "$stage"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit && ! -e triton-cache ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet sources.sha256
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source "$helper"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
printf 'waiting-for-physical-device\n' >trial.phase
acquire_910c_node "$pool" "$stage/npu-before.txt" 45 physical-device "$physical"

logical=$((2 * physical))
name="task18-swa-widths-${stage##*.}"
printf '%s\n' "$name" >container.name
mkdir triton-cache
printf 'checking-native-triton-kernels\n' >trial.phase
docker run --name "$name" --label task=TASK-18 --label "task18.run=$name" \
    --runtime runc --network none --privileged --ipc private --shm-size 8g \
    --device "/dev/davinci$logical" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$stage:/probe" -w /probe -e "ASCEND_RT_VISIBLE_DEVICES=$logical" \
    -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/probe/triton-cache \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        exec timeout --kill-after=20s 480s python3 -B /probe/probe_xllm_dynamic_swa_widths.py /probe/original /probe/dynamic
    ' >probe.stdout 2>probe.stderr
npu-smi info >npu-after.txt
printf 'checked\n' >trial.phase
