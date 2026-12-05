#!/usr/bin/env bash
set -euo pipefail
umask 077

source_stage=$(realpath -- "${1:?Verified current xLLM source stage is required}")
archive=$(realpath -- "${2:?Verified Go proxy archive is required}")
digest=${3:?The archive SHA-256 is required}
source="$source_stage/source"
module="$source/third_party/Mooncake/mooncake-common/etcd"
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ "$digest" =~ ^[0-9a-f]{64}$ ]]
[[ $(git -C "$source/third_party/Mooncake" rev-parse HEAD) == bb2c0bee9f7839789c947556341556b4c02aaeda ]]
printf '%s  %s\n' "$digest" "$archive" | sha256sum -c
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]
exec {build_fd}>"$source_stage/build.lock"
flock -n "$build_fd"
mapfile -t dirs < <(find "$source/build" -maxdepth 1 -type d -name 'cmake.linux-aarch64-*')
[[ ${#dirs[@]} == 1 ]]
build=${dirs[0]}
grep -qx 'libetcd_wrapper.so' "$build/mooncake_ha_runtime_libraries.txt"

cache=$(mktemp -d "$source/build/task18-go.XXXXXX")
tar -xzf "$archive" --no-same-owner --no-same-permissions -C "$cache" proxy
locks="$cache/go-inputs.sha256"
printf '%s  %s\n' \
  ea58170f6ae57fce68d207ae230059483bbfb1963b29e7206d9a9b95052c0df0 "$module/go.mod" \
  00ff5254ce7dafe959ba41f5227e22cc599a9a293e003c4ccff9a9f9e1290beb "$module/go.sum" >"$locks"
sha256sum -c "$locks"

docker run --rm --runtime runc --security-opt seccomp=unconfined --network none --cpus 8 --memory 16g \
  --label task=TASK-18 -v "$source:$source" -w "$module" \
  -e "GOPROXY=file://$cache/proxy" -e "GOMODCACHE=$cache/modules" -e "GOCACHE=$cache/build-cache" \
  -e GOTOOLCHAIN=local -e GOMAXPROCS=8 --entrypoint /bin/bash "$image" -lc '
    set -e
    export PATH="/usr/local/go/bin:$PATH"
    go version
    cmake --build "$1" --target build_etcd_wrapper --parallel 8
    go mod verify
  ' task18-go "$build"
sha256sum -c "$locks"
library="$build/third_party/Mooncake/mooncake-common/etcd/libetcd_wrapper.so"
readelf -h "$library" | awk '/Machine:.*AArch64/{matched=1} END{exit !matched}'
sha256sum "$library" >"$source_stage/mooncake-etcd-offline.sha256"
cat "$source_stage/mooncake-etcd-offline.sha256"
printf '%s\n' "$cache" >"$source_stage/mooncake-go-cache.txt.next"
mv -f "$source_stage/mooncake-go-cache.txt.next" "$source_stage/mooncake-go-cache.txt"
