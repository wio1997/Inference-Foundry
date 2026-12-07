#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Task stage is required}")
package=$(realpath -- "${2:?Pinned xLLM package directory is required}")
pool=$(realpath -- "${3:?Existing device pool locks are required}")
legacy=$(realpath -- "${4:?Existing legacy device locks are required}")
probe=$(realpath -- "${5:?INT8 format-cast probe is required}")
out=$(realpath -- "${6:?Private output directory is required}")
[[ "$out" == "$stage/"* && "$probe" == "$stage/"* ]]
suite=${7:-init-mode}
cases=(default 1)
work_mount=()
probe_env=()
deadline=80
if [[ "$suite" == coexist || "$suite" == coexist-deepbind ]]; then
  workspace=$(realpath -- "${8:?Prepared private TileLang package is required}")
  [[ "$workspace" == "$stage/"* && -d "$workspace/private-tree/tilelang" ]]
  cases=(cann_first tilelang_first)
  work_mount=(-v "$workspace:/work:ro")
  deadline=150
  if [[ "$suite" == coexist-deepbind ]]; then
    probe_env=(-e LD_PRELOAD= -e TASK18_PROBE_NO_PRELOAD=1)
  fi
else
  if [[ "$suite" == startup-trace ]]; then
    cases=(startup_trace)
  elif [[ "$suite" == startup-no-optional ]]; then
    overlay=$(realpath -- "${8:?Pinned initializer overlay is required}")
    [[ "$overlay" == "$stage/"* && -s "$overlay" ]]
    cases=(startup_no_optional)
    mkdir -p "$out/torch-extensions"
    work_mount=(-v "$overlay:/engine/xllm/python/__init__.py:ro" -v "${probe%/*}:/work:ro" \
      -v "$out/torch-extensions:/probe-torch-extensions")
    probe_env=(-e XLLM_PREPARE_OPTIONAL_TILELANG=0 -e TORCH_EXTENSIONS_DIR=/probe-torch-extensions)
    deadline=240
  else
    [[ "$suite" == init-mode ]]
  fi
fi
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
source "$stage/acquire_910c_node.sh"

container=
cleanup_container() {
  if [[ -n "$container" ]] && [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}}' "$container" 2>/dev/null || true) == "$container" ]]; then
    docker rm -f "$container" >/dev/null 2>&1 || true
  fi
}
finish() {
  local status=$?
  cleanup_container
  printf '%s\n' "$status" >"$out/probe.exit"
}
trap finish EXIT
trap 'exit 143' TERM

timeout --kill-after=3 14 npu-smi info >"$out/initial-npu.txt"
mapfile -t idle_cards < <(sed -nE 's/.*No running processes found in NPU ([0-7]) +\|.*/\1/p' "$out/initial-npu.txt")
physical=
for candidate in "${idle_cards[@]}"; do
  if TASK18_LEGACY_NPU_LOCK_DIR="$legacy" acquire_910c_node "$pool" "$out/npu-before.txt" 0 physical-device "$candidate"; then
    physical=$candidate
    break
  fi
done
[[ -n "$physical" ]] || exit 73
logical=$((physical * 2))
printf '%s\n' "$logical" >"$out/logical-device.txt"

for mode in "${cases[@]}"; do
  container="task18-acl-init-${out##*.}-$mode"
  mode_env=("${probe_env[@]}")
  python_args=(/probe.py tilelang_first)
  if [[ "$mode" == 1 ]]; then
    mode_env+=(-e ACL_OP_INIT_MODE=1)
  fi
  if [[ "$suite" == coexist || "$suite" == coexist-deepbind ]]; then
    python_args=(/work/probe_xllm_cann_tilelang_coexist.py "$mode" /work/private-tree)
  fi
  if [[ "$suite" == startup-trace ]]; then
    python_args=(/probe.py)
  elif [[ "$suite" == startup-no-optional ]]; then
    python_args=(/work/probe_xllm_tilelang_startup_import.py)
  fi
  status=0
  timeout --kill-after=8 "$deadline" docker run --name "$container" --label task=TASK-18 --label "task18.run=$container" \
    --runtime ascend --security-opt seccomp=unconfined --cap-add IPC_LOCK \
    --network none --ipc private --shm-size 4g --cpus 2 --memory 8g --ulimit core=0:0 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$package:/engine:ro" -v "$probe:/probe.py:ro" "${work_mount[@]}" \
    -e "ASCEND_VISIBLE_DEVICES=$logical" -e OMP_NUM_THREADS=1 -e PYTHONPATH=/engine \
    -e TRITON_BINARY_PATH=/engine/xllm/triton_npu/binary "${mode_env[@]}" \
    --entrypoint /bin/bash "$image" -lc '
      set -e
      source /usr/local/Ascend/cann/set_env.sh
      export PYTHONPATH="/engine${PYTHONPATH:+:$PYTHONPATH}"
      export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      if [[ ${TASK18_PROBE_NO_PRELOAD:-0} == 1 ]]; then
        unset LD_PRELOAD
      fi
      exec bash /opt/xllm/docker/entrypoint.sh python3 "$@"
    ' probe "${python_args[@]}" >"$out/$mode.log" 2>&1 || status=$?
  printf '%s\n' "$status" >"$out/$mode.exit"
  docker inspect --format '{{.State.OOMKilled}} {{.State.ExitCode}}' "$container" >"$out/$mode.state" 2>/dev/null || true
  cleanup_container
  container=
done
