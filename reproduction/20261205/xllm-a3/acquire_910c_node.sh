#!/usr/bin/env bash

# Source this in the service launcher. The caller retains every acquired file
# descriptor until its serving process and cleanup have both finished.
acquire_910c_node() {
  local pool=$1 snapshot=$2 timeout=${3:-300}
  local legacy=${TASK18_LEGACY_NPU_LOCK_DIR:-}
  local device fd path all_locked deadline=$((SECONDS + timeout))
  local -a opened lock_paths=()
  for device in {0..15}; do
    lock_paths+=("$pool/$device")
    [[ -z "$legacy" ]] || lock_paths+=("$legacy/device-$device.lock")
  done
  for path in "${lock_paths[@]}"; do
    if [[ ! -f "$path" ]]; then
      printf 'Missing shared NPU lock: %s\n' "$path" >&2
      return 73
    fi
  done

  while :; do
    opened=()
    all_locked=true
    for path in "${lock_paths[@]}"; do
      exec {fd}<>"$path"
      opened+=("$fd")
      if ! flock -n "$fd"; then
        all_locked=false
        break
      fi
    done
    if [[ $all_locked == true ]] && npu-smi info > "$snapshot" &&
       [[ "$(grep -c 'No running processes found in NPU' "$snapshot" || true)" == 8 ]]; then
      return 0
    fi
    for fd in "${opened[@]}"; do
      exec {fd}>&-
    done
    if (( SECONDS >= deadline )); then
      printf 'A complete idle 910C node did not become available within the lease wait\n' >&2
      return 73
    fi
    sleep 10
  done
}
