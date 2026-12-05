#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"

image=quay.io/ascend/vllm-ascend
manifest=sha256:ceeb43a7cc175e24e30d3c74e269b85e7efaf68b1ee55e5661db6e3e7d025517
config=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
tag=task18-vllm-reference:0.32.0rc1-a3
destination="$root/reference-images/vllm-v0.32.0rc1-a3"
mkdir -p -- "$destination"

check_docker_image() {
  [[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$1" 2>/dev/null) == "$config arm64" ]]
}

if ! check_docker_image "$config"; then
  if [[ ! -s "$destination/verified-manifest.sha256" ]]; then
    timeout 3600 skopeo --override-arch arm64 copy --retry-times 5 --preserve-digests \
      "docker://$image@$manifest" "dir:$destination"
    printf '%s  %s\n' "${manifest#sha256:}" "$destination/manifest.json" |
      sha256sum --check -
    printf '%s\n' "$manifest" > "$destination/verified-manifest.sha256"
  fi
  if docker image inspect "$tag" >/dev/null 2>&1 && ! check_docker_image "$tag"; then
    printf 'The task-owned reference tag points to an unexpected image\n' >&2
    exit 1
  fi
  timeout 1200 skopeo --override-arch arm64 copy "dir:$destination" "docker-daemon:$tag"
fi

check_docker_image "$config"
printf '%s %s %s\n' "$image@$manifest" "$config" arm64 > "$destination/docker-image-receipt.txt"
