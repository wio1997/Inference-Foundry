#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
shift
cd -- "$stage"
exec {guard}>export.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >export.exit.next
    mv -f -- export.exit.next export.exit
}
trap finish EXIT
trap 'exit 143' TERM

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
for device in "$@"; do
    [[ "$device" =~ ^([0-9]|1[0-5])$ ]]
    directory="$stage/rank-$device"
    mapfile -t traces < <(find "$directory" -mindepth 1 -maxdepth 1 -type d -name 'PROF_*' -print)
    (( ${#traces[@]} == 1 ))
    [[ -f "${traces[0]}/device_$device/end_info.$device.done" ]]
    timeout --kill-after=20 900 docker run --rm --runtime runc --network none --cpus 3 --memory 20g \
        --security-opt seccomp=unconfined --ulimit core=0:0 \
        --label task=TASK-18 --label "task18.run=xllm-first-wave-export-$device" \
        -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -v "$directory:/capture" \
        --entrypoint /bin/bash "$image" -c '
            set -e
            source /usr/local/Ascend/cann-9.3.0/set_env.sh
            msprof --export=on --type=db --output="/capture/$1"
        ' first-wave-db "${traces[0]##*/}" >"rank-$device-export.log" 2>&1
    mapfile -t databases < <(find "$directory" -type f -name 'msprof_*.db' -print)
    (( ${#databases[@]} == 1 ))
    printf '%s\n' "${databases[0]}" >"rank-$device-db.path"
done
