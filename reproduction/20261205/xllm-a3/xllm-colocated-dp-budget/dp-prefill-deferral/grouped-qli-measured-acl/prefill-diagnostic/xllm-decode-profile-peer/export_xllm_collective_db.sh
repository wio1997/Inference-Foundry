#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
shift
cd "$stage"
exec {guard}>export.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >export.exit.next; mv -- export.exit.next export.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet raw-archives.sha256

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
for rank in "$@"; do
    [[ "$rank" =~ ^([0-9]|1[0-5])$ ]]
    output="$stage/rank-$rank"
    mkdir "$output"
    tar -xzf "rank-$rank-raw.tar.gz" -C "$output"
    mapfile -t traces < <(find "$output" -mindepth 1 -maxdepth 1 -type d -name 'PROF_*' -print)
    (( ${#traces[@]} == 1 ))
    timeout --kill-after=20 900 docker run --rm --runtime runc --network none --cpus 4 --memory 20g \
        --security-opt seccomp=unconfined --ulimit core=0:0 \
        --label task=TASK-18 --label "task18.run=xllm-collective-db-$rank" \
        -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -v "$output:/capture" \
        --entrypoint /bin/bash "$image" -c '
            set -e
            source /usr/local/Ascend/cann-9.3.0/set_env.sh
            msprof --export=on --type=db --output="/capture/$1"
        ' collective-db "${traces[0]##*/}" >"rank-$rank-export.log" 2>&1
    mapfile -t databases < <(find "$output" -type f -name 'msprof_*.db' -print)
    (( ${#databases[@]} == 1 ))
    printf '%s\n' "${databases[0]}" >"rank-$rank-db.path"
done
