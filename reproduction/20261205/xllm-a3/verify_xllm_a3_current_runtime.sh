#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
source_stage="$root/source-input"
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
exec {verify_fd}>current-runtime-cpu.lock
flock -n "$verify_fd"
finish() {
  local status=$?
  printf '%s\n' "$status" >current-runtime-cpu.exit.next
  mv -f current-runtime-cpu.exit.next current-runtime-cpu.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 10800))
until [[ -s current-native-build.exit ]]; do
  (( SECONDS < deadline )) || exit 75
  sleep 45
done
status=$(cat current-native-build.exit)
[[ "$status" == 0 ]] || exit "$status"
package=$(realpath -- "$(cat "$source_stage/package-ready.txt")")
[[ "$package" == "$source_stage/source/build/lib.linux-aarch64-"* && -x "$package/xllm/xllm" ]]
sha256sum -c "$source_stage/current-build.sha256"
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]
timeout --kill-after=10 120 docker run --rm --runtime runc --security-opt seccomp=unconfined --network none \
  --cpus 1 --memory 1600m --label task=TASK-18 -e OMP_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e "TRITON_BINARY_PATH=$package/xllm/triton_npu/binary" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$package:$package:ro" --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec bash /opt/xllm/docker/entrypoint.sh bash -c '"'"'
      set -e
      links=$(ldd "$1")
      printf "%s\n" "$links"
      if grep -q "not found" <<<"$links"; then exit 78; fi
      exec "$1" --help
    '"'"' task18-help "$1"
  ' task18-cann "$package/xllm/xllm"
