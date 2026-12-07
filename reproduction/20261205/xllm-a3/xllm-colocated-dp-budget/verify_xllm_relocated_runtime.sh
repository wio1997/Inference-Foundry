#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
trial=$(realpath -- "$2")
package=$(realpath -- "$(cat "$trial/package-ready.txt")")
[[ "$trial" == "$root/log/v41-acl-candidate."* && "$package" == "$trial/source/build/"* ]]
binary="$package/xllm/xllm"
printf '%s  %s\n' "$(cat "$trial/engine.sha256")" "$binary" | sha256sum --check --quiet
readelf -d "$binary" >"$trial/relocated-elf-dynamic.log"
grep -Fq '$ORIGIN' "$trial/relocated-elf-dynamic.log"
if grep -Fq '\$ORIGIN' "$trial/relocated-elf-dynamic.log"; then
    exit 65
fi

cat >"$trial/relocated-runtime-inner.sh" <<'INNER'
set -euo pipefail
binary="$XLLM_PACKAGE_DIR/xllm/xllm"
deps=$(ldd "$binary")
if grep -Fq 'not found' <<<"$deps"; then
    grep -F 'not found' <<<"$deps"
    exit 76
fi
grep -Fq "libetcd_wrapper.so => $XLLM_PACKAGE_DIR/xllm/libetcd_wrapper.so" <<<"$deps"
code=0
"$binary" --help || code=$?
(( code == 0 || code == 1 ))
INNER

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
timeout --kill-after=5 120 docker run --rm --runtime runc --network none --security-opt seccomp=unconfined --cpus 2 --memory 8g -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e "XLLM_PACKAGE_DIR=$package" -v "$root:$root:ro" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export TRITON_BINARY_PATH="$XLLM_PACKAGE_DIR/xllm/triton_npu/binary"
    exec bash /opt/xllm/docker/entrypoint.sh bash "$1"
' -- "$trial/relocated-runtime-inner.sh" >"$trial/relocated-runtime-help.log" 2>&1
grep -q -- 'disable_graph_warmup' "$trial/relocated-runtime-help.log"
printf '0\n' >"$trial/relocated-runtime.exit"
