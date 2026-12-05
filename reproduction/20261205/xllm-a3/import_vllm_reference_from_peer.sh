#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
parent=${1:?Quay copy supervisor PID is required}
child=${2:?Quay copy process PID is required}
output="$root/reference-images/vllm-v0.32.0rc1-a3-peer"
archive="$output/reference-docker.tar.zst"

owns_supervisor() {
  [[ $(ps -p "$parent" -o args=) == 'bash stage_vllm_reference_image.sh' &&
     $(readlink "/proc/$parent/cwd") == "$root" ]]
}

deadline=$((SECONDS + 53000))
for marker in log/sglang-numeric-device-smoke.exit log/xllm-mc2-512-queue.exit \
              log/xllm-smoke-pr2844.exit log/xllm-aisbench-pr2844.exit log/vllm-peer-archive-stage.exit; do
  until [[ -s "$marker" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 30
  done
done

actual=$(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image" 2>/dev/null || true)
if [[ "$actual" == "$image arm64" ]]; then
  printf '%s\n' 'Exact image is already loaded.'
  exit 0
fi

manifest="$root/reference-images/vllm-v0.32.0rc1-a3/manifest.json"
manifest_sha=ceeb43a7cc175e24e30d3c74e269b85e7efaf68b1ee55e5661db6e3e7d025517
if { owns_supervisor && [[ -s "$manifest" && $(sha256sum "$manifest" | cut -d ' ' -f 1) == "$manifest_sha" ]]; } ||
   [[ $(cat log/vllm-peer-archive-stage.exit) != 0 || ! -s "$archive" ]]; then
  if owns_supervisor; then
    kill -CONT "$parent"
  fi
  printf '%s\n' 'The registry stage owns the import.'
  exit 75
fi

if owns_supervisor; then
  status=$(ps -p "$parent" -o stat=)
  [[ "$status" == T* ]] || { printf '%s\n' 'Registry import supervisor is active.' >&2; exit 75; }
fi
resume_on_failure() {
  local status=$?
  if ((status != 0)) && owns_supervisor; then
    kill -CONT "$parent"
  fi
}
trap resume_on_failure EXIT
sha256sum --check "$output/archive.sha256"
zstd -q -d -c -- "$archive" | docker image load -q
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf '%s %s\n' "$image" arm64 > "$output/docker-image-receipt.txt"

command=$(ps -p "$child" -o args= || true)
if [[ "$command" == skopeo\ --override-arch\ arm64\ copy* &&
      "$command" == *"$root/reference-images/vllm-v0.32.0rc1-a3"* ]]; then
  kill -TERM "$child" || true
fi
if owns_supervisor; then
  kill -TERM "$parent" || true
  kill -CONT "$parent" || true
fi
