#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
pool=$(realpath -e "$2")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$3")
physical=${4:-0}
[[ "$physical" =~ ^[0-7]$ ]]
logical=$((2 * physical))
mode=${5:-runtime}
fixture=${6:-cutoff}
cd "$job"
exec {guard}>probe.lock
flock -n "$guard"
[[ ! -e probe.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS
source acquire_910c_node.sh
case "$mode" in
    runtime)
        scope=physical-device
        access=(--runtime ascend --security-opt seccomp=unconfined -e "ASCEND_VISIBLE_DEVICES=$logical")
        ;;
    node)
        scope=full
        access=(--privileged -e "ASCEND_RT_VISIBLE_DEVICES=$logical")
        ;;
    *) exit 64 ;;
esac
case "$fixture" in
    cutoff)
        probe=(/proof/check_c256_fused_cutoff.py /proof/reference --device npu --timing --receipt /proof/device.json)
        ;;
    gather-pages)
        probe=(/proof/check_gather_page_tables.py /proof/reference/qli_virtual_pages.py
               /proof/qli_virtual_pages_gathered.py --device npu --receipt /proof/device.json)
        ;;
    prefix-lengths)
        probe=(/proof/check_mode3_prefix_lengths.py
               --finalizer-source /proof/reference/prepare_indexer_indices.py
               --device npu --receipt /proof/device.json)
        ;;
    *) exit 64 ;;
esac
printf 'acquiring-%s-%s\n' "$scope" "$physical" >probe.phase
acquire_910c_node "$pool" "$job/npu-before.txt" 90 "$scope" "$physical"
task18_910c_node_idle "$job/npu-before.txt" 4096

image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect -f '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
name="task18-cold256-fused-qli-${job##*.}"
printf '%s\n' "$name" >container.name
printf 'running-equality-and-device-timing\n' >probe.phase
status=0
timeout --kill-after=20 420 docker run --rm "${access[@]}" --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus 3 --memory 10g \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e TRITON_CACHE_DIR=/proof/triton-cache \
    -v "$job:/proof" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann-9.2.0/set_env.sh
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
        exec python3 -B "$@"
    ' _ "${probe[@]}" >device.log 2>&1 || status=$?
if docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null | grep -qx true; then
    docker wait "$name" >container.wait || true
fi
npu-smi info >npu-after.txt
((status == 0)) || exit "$status"
test -s device.json
printf 'device-equality-and-timing-verified\n' >probe.phase
