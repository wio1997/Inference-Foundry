#!/usr/bin/env bash

# Source this in the service launcher. The caller retains every acquired file
# descriptor until its serving process and cleanup have both finished.
acquire_910c_node() {
  local pool=$1 snapshot=$2 timeout=${3:-300}
  local device fd all_locked deadline=$((SECONDS + timeout))
  local -a opened
  for device in {0..15}; do
    if [[ ! -f "$pool/$device" ]]; then
      printf 'Missing shared NPU lock for logical device %s\n' "$device" >&2
      return 73
    fi
  done

  while :; do
    opened=()
    all_locked=true
    for device in {0..15}; do
      exec {fd}<>"$pool/$device"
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
