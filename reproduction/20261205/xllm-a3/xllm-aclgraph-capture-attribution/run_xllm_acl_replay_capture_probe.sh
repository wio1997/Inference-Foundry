#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$3")
physical=$4
visible_count=${5:-1}
[[ "$visible_count" == 1 || "$visible_count" == 2 ]]
cd "$stage"
exec {guard}>probe.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >probe.exit.next; mv -- probe.exit.next probe.exit; }
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --quiet fixture.sha256
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source ./acquire_910c_node.sh
acquire_910c_node "$pool" "$stage/npu-before.txt" 600 physical-device "$physical"
logical=$((2 * physical))
visible=$logical
if [[ "$visible_count" == 2 ]]; then visible="$logical,$((logical + 1))"; fi
printf '%s %s\n' "$physical" "$logical" >selection.txt

mkdir -p ascend-device
timeout --kill-after=15 240 docker run --rm --runtime ascend --network host --cpus 4 --memory 12g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    --label task18.run=xllm-acl-replay-capture \
    -e "ASCEND_VISIBLE_DEVICES=$visible" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e ASCEND_PROCESS_LOG_PATH=/probe/ascend-device \
    -v "$stage:/probe" --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        cd /probe
        cc -O2 -shared -fPIC -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" \
          acl_profile_hooks.c -o acl_profile_hooks.so -lascendcl
        for arm in eager graph; do
            bash /opt/xllm/docker/entrypoint.sh python3 -Bu probe_xllm_acl_replay_capture.py "$arm" "$arm" \
                --expected-devices "$1" >"$arm.log" 2>&1
        done
    ' acl-probe "$visible_count" >probe.log 2>&1
