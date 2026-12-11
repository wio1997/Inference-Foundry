#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e "$1")
original=$(realpath -e "$2")
lease_helper=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
shift 5
senders=("$@")
if (( ${#senders[@]} == 0 )); then senders=(4); fi
for count in "${senders[@]}"; do [[ $count =~ ^(4|8|12)$ ]]; done
cd "$stage"
exec {run_lock}>controller.lock
flock -n "$run_lock"
[[ ! -e controller.exit && ! -e event.log ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >controller.exit.next
    mv -- controller.exit.next controller.exit
}
trap finish EXIT
trap 'exit 143' TERM

python3 -B - "$original" <<'PY' >provider-binding.json
from hashlib import sha256
import json
from pathlib import Path
import sys
from prepare_megamoe_workspace_witness import once, render

source = Path(sys.argv[1])
header = (source / 'aclnn_common.h').read_bytes()
implementation = (source / 'mega_moe.cpp').read_bytes()
overrides = render(header, implementation)
watermark = r'''        static thread_local unsigned long long recorded_bytes = 0; \
        if (workspace_bytes_for_trace > recorded_bytes && workspace_bytes_for_trace >= (1ULL << 30)) { \
            recorded_bytes = workspace_bytes_for_trace; \
            report_workspace("watermark"); \
        } \
'''
overrides['mega_moe.cpp'] = once(
    overrides['mega_moe.cpp'], watermark, '        report_workspace("query"); \\\n',
)
output = Path('provider')
output.mkdir()
for name, contents in overrides.items():
    (output / name).write_text(contents)
print(json.dumps({name: sha256((output / name).read_bytes()).hexdigest() for name in overrides}, indent=2))
PY

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source "$lease_helper"
printf 'waiting-for-910c-lease\n' >controller.phase
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_MAX_IDLE_HBM_MIB=4096
acquire_910c_node "$pool" "$stage/npu-before.txt" 60

devices=()
for device in {0..15}; do devices+=(--device "/dev/davinci$device"); done
name="task18-megamoe-recv-${stage##*.}"
printf '%s\n' "$name" >container.name
provider=/usr/local/Ascend/cann-9.3.0.P256/python/site-packages/cann_ops_transformer
mkdir -p torch_extensions torchrun
printf 'running-native-paired-probe\n' >controller.phase
docker run --name "$name" --label task=TASK-18 --label "task18.run=$name" \
    --runtime runc --network host --privileged --ipc private --shm-size 64g --ulimit memlock=-1 \
    "${devices[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$stage:/probe" -v "$stage/provider/aclnn_common.h:$provider/common/aclnn_common.h:ro" \
    -v "$stage/provider/mega_moe.cpp:$provider/csrc/mc2/mega_moe.cpp:ro" \
    -w /probe -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=512 -e HCCL_CONNECT_TIMEOUT=240 \
    -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    -e TORCH_EXTENSIONS_DIR=/probe/torch_extensions -e MAX_JOBS=4 \
    -e "TASK18_MEGA_PROBE_SENDERS=${senders[*]}" \
    --entrypoint /bin/bash "$image" -lc '
        set -e
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        read -r -a senders <<< "$TASK18_MEGA_PROBE_SENDERS"
        exec timeout --kill-after=30s 900s python3 -m torch.distributed.run --standalone \
            --nproc-per-node=16 --log-dir /probe/torchrun --redirects 3 \
            /probe/probe_xllm_a3_megamoe_receive.py --senders "${senders[@]}"
    ' >event.log 2>&1
npu-smi info >npu-after.txt
printf 'finished-native-paired-probe\n' >controller.phase
