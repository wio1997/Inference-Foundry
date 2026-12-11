#!/usr/bin/env bash

# Source this in the service launcher. The caller retains every acquired file
# descriptor until its serving process and cleanup have both finished.
task18_910c_node_idle() {
  local snapshot=$1 max_idle_hbm=${2:-}
  [[ "$(grep -c 'No running processes found in NPU' "$snapshot" || true)" == 8 ]] || return 1
  [[ -n "$max_idle_hbm" ]] || return 0
  awk -F'|' -v limit="$max_idle_hbm" '
    $2 ~ /^[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]*$/ &&
    $3 ~ /^[[:space:]]*[0-9a-fA-F:.]+[[:space:]]*$/ {
      n = split($4, parts, "/")
      if (n < 2) {bad = 1; next}
      used = parts[n-1]
      sub(/[[:space:]]+$/, "", used)
      sub(/^.*[[:space:]]/, "", used)
      if (used !~ /^[0-9]+$/ || parts[n]+0 != 65536 || used+0 > limit) bad = 1
      seen++
    }
    END {exit (seen != 16 || bad)}
  ' "$snapshot"
}

acquire_910c_node() {
  local pool=$1 snapshot=$2 timeout=${3:-300}
  local scope=${4:-full}
  local physical=${5:-0}
  local legacy=${TASK18_LEGACY_NPU_LOCK_DIR:-}
  local secondary_legacy=${TASK18_SECONDARY_LEGACY_NPU_LOCK_DIR:-}
  local max_idle_hbm=${TASK18_MAX_IDLE_HBM_MIB:-}
  local device fd path all_locked previous_umask mapping deadline=$((SECONDS + timeout)) first_device=0 last_device=15
  local -a opened lock_paths=()
  for path in "$pool" "$legacy" "$secondary_legacy"; do
    if [[ -n "$path" && ! -d "$path" ]]; then
      printf 'Missing shared NPU lock directory: %s\n' "$path" >&2
      return 73
    fi
  done
  if [[ "$scope" == first-physical-device || "$scope" == physical-device ]]; then
    [[ -n "$legacy" ]] || return 73
    [[ "$physical" =~ ^[0-7]$ ]] || return 73
    [[ "$scope" != first-physical-device || "$physical" == 0 ]] || return 73
    first_device=$((2 * physical))
    last_device=$((first_device + 1))
    mapping=$(npu-smi info -m | awk -v physical="$physical" '$1 == physical && $3 ~ /^[0-9]+$/ {print $3}') || return 73
    [[ "$mapping" == "$(printf '%s\n%s' "$first_device" "$last_device")" ]] || return 73
  elif [[ "$scope" == two-physical-devices ]]; then
    [[ -n "$legacy" && "$physical" =~ ^[0-6]$ ]] || return 73
    first_device=$((2 * physical))
    last_device=$((first_device + 3))
    mapping=$(npu-smi info -m | awk -v p="$physical" '($1 == p || $1 == p+1) && $3 ~ /^[0-9]+$/ {print $3}') || return 73
    [[ "$mapping" == "$(seq "$first_device" "$last_device")" ]] || return 73
  elif [[ "$scope" != full ]]; then
    return 73
  fi
  [[ -z "$max_idle_hbm" || "$max_idle_hbm" =~ ^[0-9]+$ ]] || return 73
  for ((device = first_device; device <= last_device; device++)); do
    lock_paths+=("$pool/$device")
    [[ -z "$legacy" ]] || lock_paths+=("$legacy/device-$device.lock")
    if [[ -n "$secondary_legacy" && "$secondary_legacy" != "$legacy" ]]; then
      lock_paths+=("$secondary_legacy/device-$device.lock")
    fi
  done

  previous_umask=$(umask)
  while :; do
    opened=()
    all_locked=true
    for path in "${lock_paths[@]}"; do
      umask 022
      if exec {fd}>>"$path"; then
        umask "$previous_umask"
      else
        umask "$previous_umask"
        all_locked=false
        break
      fi
      opened+=("$fd")
      if ! flock -n "$fd"; then
        all_locked=false
        break
      fi
    done
    if [[ $all_locked == true ]] && npu-smi info > "$snapshot"; then
      if [[ "$scope" == two-physical-devices ]]; then
        if grep -Eq "No running processes found in NPU $physical[[:space:]]*\|" "$snapshot" &&
           grep -Eq "No running processes found in NPU $((physical + 1))[[:space:]]*\|" "$snapshot"; then
          return 0
        fi
      elif [[ "$scope" != full ]]; then
        grep -Eq "No running processes found in NPU $physical[[:space:]]*\|" "$snapshot" && return 0
      elif task18_910c_node_idle "$snapshot" "$max_idle_hbm"; then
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
