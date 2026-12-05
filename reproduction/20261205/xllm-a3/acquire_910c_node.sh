#!/usr/bin/env bash

# Source this in the service launcher. The caller retains every acquired file
# descriptor until its serving process and cleanup have both finished.
acquire_910c_node() {
  local pool=$1 snapshot=$2 timeout=${3:-300}
  local scope=${4:-full}
  local legacy=${TASK18_LEGACY_NPU_LOCK_DIR:-}
  local device fd path all_locked deadline=$((SECONDS + timeout)) last_device=15
  local -a opened lock_paths=()
  if [[ "$scope" == first-physical-device ]]; then
    [[ -n "$legacy" ]] || return 73
    [[ $(npu-smi info -m | awk '$1 == 0 && $3 ~ /^[0-9]+$/ {print $3}') == $'0\n1' ]] || return 73
    last_device=1
  elif [[ "$scope" != full ]]; then
    return 73
  fi
  for ((device = 0; device <= last_device; device++)); do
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
    if [[ $all_locked == true ]] && npu-smi info > "$snapshot"; then
      if [[ "$scope" == first-physical-device ]]; then
        grep -Eq 'No running processes found in NPU 0[[:space:]]*\|' "$snapshot" && return 0
      elif [[ "$(grep -c 'No running processes found in NPU' "$snapshot" || true)" == 8 ]]; then
        return 0
      fi
    fi
    for fd in "${opened[@]}"; do
      exec {fd}>&-
    done
    if (( SECONDS >= deadline )); then
      printf 'The requested 910C device scope did not become idle within the lease wait\n' >&2
      return 73
    fi
    sleep 10
  done
}
