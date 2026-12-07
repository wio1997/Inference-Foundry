#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
pool=$(realpath -- "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$3")
first=${4:-1}
second=${5:-3}
driver=${6:-ascend}
[[ "$first" =~ ^[0-7]$ && "$second" =~ ^[0-7]$ && "$first" -lt "$second" ]]
[[ "$driver" == ascend || "$driver" == runc ]]
cd "$stage"
exec {guard}>probe.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >probe.exit.next; mv -- probe.exit.next probe.exit; }
trap finish EXIT
trap 'exit 143' TERM
test "$(cat bridge.exit)" = 0
sha256sum --check --quiet bridge.sha256
sha256sum --check --quiet vendor.sha256
source ./acquire_910c_node.sh
if [[ -s preceding-profile.path ]]; then
    prior=$(realpath -- "$(cat preceding-profile.path)")
    [[ "$prior" == */log/xllm-acl-target-route-profile.* ]]
    exec {prior_guard}<"$prior/profile.lock"
    flock -s -w 155000 "$prior_guard"
    test -s "$prior/profile.exit"
    exec {prior_guard}<&-
fi

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
export TASK18_MAX_IDLE_HBM_MIB=16384
test "$(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image")" = "$image arm64"
mkdir -p fuseep-ascend
visible="$((2 * first)),$((2 * first + 1)),$((2 * second)),$((2 * second + 1))"
devices=(--runtime "$driver" -e "ASCEND_VISIBLE_DEVICES=$visible")
if [[ "$driver" == runc ]]; then
    for logical in "$((2 * first))" "$((2 * first + 1))" "$((2 * second))" "$((2 * second + 1))"; do
        devices+=(--device="/dev/davinci$logical")
    done
    devices+=(--device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc
        -e "ASCEND_RT_VISIBLE_DEVICES=$visible"
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro)
fi

measure() (
    # The short leases are attempted together. A failed pair releases any
    # first-card lock before the controller tries again.
    acquire_910c_node "$pool" "$stage/npu-first.txt" 0 physical-device "$first" || return 73
    acquire_910c_node "$pool" "$stage/npu-second.txt" 0 physical-device "$second" || return 73
    [[ -z $(ss -Hl 'sport = :29547') ]] || return 74
    printf 'physical %s,%s / logical %s\n' "$first" "$second" "$visible" >selection.txt
    rc=0
    for layout in nd nz; do
        status=0
        timeout --kill-after=15 300 docker run --rm "${devices[@]}" --network host --cpus 8 --memory 32g \
            --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
            --label "task18.run=xllm-fused-ep-$layout" \
            -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
            -e HCCL_BUFFSIZE=200 -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=120 \
            -e ASCEND_PROCESS_LOG_PATH=/work/fuseep-ascend \
            -v "$stage:/work" --entrypoint /bin/bash "$image" -lc '
                set -e
                cd /work
                source /usr/local/Ascend/cann/set_env.sh
                test "$CANN_VERSION" = 9.3.0
                export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                export ASCEND_CUSTOM_OPP_PATH="$PWD/fused-ep-install/packages/vendors/xllm_kernel"
                export PYTHONPATH="$PWD/bridge-preflight${PYTHONPATH:+:$PYTHONPATH}"
                opts=()
                if [[ $1 == nz ]]; then opts=(--nz); fi
                exec bash /opt/xllm/docker/entrypoint.sh python3 -B -m torch.distributed.run \
                    --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=29547 \
                    probe_xllm_fused_ep.py bridge/task18_xllm_fused_ep.so "${opts[@]}"
            ' fused-ep "$layout" >"$layout.jsonl" 2>"$layout.log" || status=$?
        printf '%s\n' "$status" >"$layout.exit"
        (( status == 0 )) || rc=$status
    done
    exit "$rc"
)

deadline=$((SECONDS + 1200))
while :; do
    status=0
    measure || status=$?
    if (( status != 73 )) || [[ -s selection.txt ]]; then exit "$status"; fi
    (( SECONDS < deadline )) || exit 73
    sleep 20
done
