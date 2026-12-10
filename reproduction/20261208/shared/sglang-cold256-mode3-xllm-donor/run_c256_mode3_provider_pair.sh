#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$4")
cd "$job"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -e pair.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

sglang=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
xllm=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
for image in "$sglang" "$xllm"; do
    [[ $(docker image inspect -f '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
done
printf '%s  %s\n' \
    8e3b81dafff83cbd7719244f98de306c0eb4a5fcd7f1fe470d335e56deb34f6e probe-package.sha256 \
    | sha256sum --check --strict --quiet
sha256sum --check --strict --quiet probe-package.sha256
[[ $(readlink probe-bridge/ascendc_opp) == ../qli-v3-install/packages/vendors ]]
printf 'generating-shared-mode3-operands\n' >pair.phase
cpu=(docker run --rm --runtime runc --network none --cpus 2 --memory 8g
     --label task=TASK-18 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCEND_VISIBLE_DEVICES=void
     -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -v "$job:/proof" --entrypoint /bin/bash)
if [[ -s fixture.pt ]]; then
    sha256sum --check --strict --quiet fixture.sha256
    test -s fixture.json
else
    "${cpu[@]}" "$sglang" -lc 'exec python3 -B /proof/probe_mode3_provider_pair.py generate /proof/fixture.pt' >fixture.json
    sha256sum fixture.pt >fixture.sha256
fi

printf '%s  %s\n' \
    601ae0f13cc8f9326d0ac8c450d72cfdbc48d6b1074b28a4c61f101d46120b32 "$control/runtime/compat/candidate_build_g8/lib/_sglang_v41_a3_g4.cpython-312-aarch64-linux-gnu.so" \
    327bf0843aecc1cdea1633ac2131fcdd5ad9fe7e7a06bd7f985fbe1bcfd1d74a "$control/runtime/compat/vendor_strict_host_g2/op_api/lib/libsglang_v41_a3_opapi.so" \
    633400f9520fc6fefb725f6e96acaad1eaa057bd7d1b429ee07459a473655b85 "$control/launch.sh" \
    | sha256sum --check --strict --quiet
production_pythonpath=$(python3 -B - "$control/launch.sh" <<'PY'
from pathlib import Path
import shlex
import sys
argv = shlex.split(Path(sys.argv[1]).read_text())
value, = (part.split("=", 1)[1] for i, part in enumerate(argv)
          if i and argv[i - 1] == "-e" and part.startswith("PYTHONPATH="))
print(value)
PY
)
source acquire_910c_node.sh
printf 'acquiring-primary-for-serial-provider-pair\n' >pair.phase
TASK18_MAX_IDLE_HBM_MIB=4096 acquire_910c_node "$pool" "$job/npu-before.txt" 120

device=(docker run --rm --privileged --network none --cpus 4 --memory 12g
        --label task=TASK-18 -e ASCEND_RT_VISIBLE_DEVICES=2 -e OMP_NUM_THREADS=1
        -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0
        -v "$job:/proof" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
        --entrypoint /bin/bash)
for arm in sglang-a xllm-a xllm-b sglang-b; do
    name="task18-c256-mode3-$arm-${job##*.}"
    printf 'running-%s\n' "$arm" >pair.phase
    status=0
    if [[ "$arm" == sglang-* ]]; then
        timeout --kill-after=20 300 "${device[@]}" --name "$name" --label "task18.run=$name" \
            -e "PYTHONPATH=$production_pythonpath" \
            -v "$control/runtime:/task:ro" -v "$control/overlay:/tail-code:ro" "$sglang" -lc '
                set -e
                source /usr/local/Ascend/cann-9.2.0/set_env.sh
                export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
                export SGLANG_V41_CANDIDATE_VENDOR_ROOT=/task/compat/vendor_strict_host_g2
                export SGLANG_V41_CANDIDATE_EXTENSION=/task/compat/candidate_build_g8/lib/_sglang_v41_a3_g4.cpython-312-aarch64-linux-gnu.so
                export SGLANG_V41_A3_OPAPI_LIBRARY=/task/compat/vendor_strict_host_g2/op_api/lib/libsglang_v41_a3_opapi.so
                export ASCEND_CUSTOM_OPP_PATH=$SGLANG_V41_CANDIDATE_VENDOR_ROOT:${ASCEND_CUSTOM_OPP_PATH:-}
                exec python3 -B /proof/probe_mode3_provider_pair.py run /proof/fixture.pt sglang "/proof/$1.json" "/proof/$1.pt"
            ' _ "$arm" >"$arm.log" 2>&1 || status=$?
    else
        timeout --kill-after=20 300 "${device[@]}" --name "$name" --label "task18.run=$name" \
            "$xllm" -lc '
                set -e
                source /usr/local/Ascend/cann-9.3.0/set_env.sh
                export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
                vendors=/proof/qli-v3-install/packages/vendors
                test -s "$vendors/xllm_kernel/op_api/lib/libcust_opapi.so"
                export ASCEND_CUSTOM_OPP_PATH="$vendors/xllm_kernel:$vendors/xllm_kernel_math"
                exec python3 -B /proof/probe_mode3_provider_pair.py run /proof/fixture.pt xllm "/proof/$1.json" "/proof/$1.pt"
            ' _ "$arm" >"$arm.log" 2>&1 || status=$?
    fi
    if docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null | grep -qx true; then
        docker wait "$name" >"$arm.container.wait" || true
    fi
    ((status == 0)) || exit "$status"
    sha256sum --check --strict --quiet fixture.sha256
    npu-smi info >"$arm.npu-after.txt"
    task18_910c_node_idle "$arm.npu-after.txt"
done
printf 'comparing-native-and-chronological-indices\n' >pair.phase
"${cpu[@]}" "$sglang" -lc 'exec python3 -B /proof/probe_mode3_provider_pair.py summarize /proof /proof/mode3-provider-pair.json'
test -s mode3-provider-pair.json
printf 'mode3-provider-pair-verified\n' >pair.phase
