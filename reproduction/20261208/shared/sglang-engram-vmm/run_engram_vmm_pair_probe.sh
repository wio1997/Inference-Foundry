#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
previous=$(realpath -e -- "$2")
pool=$(realpath -e -- "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e -- "$4")
method=${5:-memcpy}
[[ "$method" == memcpy || "$method" == lookup ]]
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
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf '%s  libengram_host_vmm.so\n' ac53eb25abd5da210500ade7e21caa1a722caefcc14230db64ef6fb96f14e0d5 | sha256sum -c

printf 'waiting-for-previous-registered-host-benchmark\n' >probe.phase
pid=$(cat "$previous/trial.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$previous/trial.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$previous/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$previous/trial.exit") == 0 ]]
native=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate_container_name"])' "$previous/arm/preflight.json")
[[ -z $(docker ps --filter "name=^$native\$" --format '{{.Names}}') ]]
export local_tools="$previous/arm" TASK18_MAX_IDLE_HBM_MIB=4096
source "$previous/arm/acquire_910c_node.sh"
printf 'acquiring-node-for-two-process-vmm-probe\n' >probe.phase
acquire_910c_node "$pool" "$job/npu-before.txt" 1200
printf 'probing-cann92-vmm-cross-device-read\n' >probe.phase
timeout --kill-after=15 200 docker run --rm --runtime ascend --network none --cpus 4 --memory 6g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label "task18.run=$(basename "$job")" -e ASCEND_VISIBLE_DEVICES=0,2 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e TRITON_CACHE_DIR=/probe/triton \
    -v "$job:/probe" --entrypoint bash "$image" -c '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        exec python3 -Bu /probe/probe_engram_vmm_pair.py --method "$1"
    ' pair "$method" >vmm-pair.stdout 2>vmm-pair.stderr
printf 'cann92-vmm-pair-probe-complete\n' >probe.phase
