#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
node=${1:?Verified BAAI compile node is required}
peer_stage=${2:?Latest xLLM compile directory is required}
[[ "$node" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]
[[ "$peer_stage" =~ ^/data/tiankuan/yxy/task-18-xllm-current-build\.[[:alnum:]]+$ ]]
peer=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=5 "root@$node")
registry="$root/reference-images/xllm-official-a3-current"
mkdir -p "$registry"
exec {receiver_fd}>"$registry/package-receiver.lock"
flock -n "$receiver_fd"

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
head=2437a395e2840fe7bed127babf34f5817d3fe5d6
source_stage=$(cat log/xllm-a3-current-source-resolution.path)
[[ "$source_stage" == "$root/xllm-a3-current-archive."* ]]
[[ $(git -C "$source_stage/source" rev-parse HEAD) == "$head" ]]
overlay=$(sha256sum "$source_stage/applied-overlay.patch" | cut -d ' ' -f 1)
deadline=$((SECONDS + 21600))
until rc=$("${peer[@]}" -n "cd '$peer_stage' && cat current-native-build.exit" 2>/dev/null) && [[ "$rc" =~ ^[0-9]+$ ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 30
done
[[ "$rc" == 0 ]] || exit "$rc"

export_path=$("${peer[@]}" "cd '$peer_stage' && bash -s -- '$image' '$head' '$overlay'" <<'EXPORT_PACKAGE'
set -euo pipefail
umask 077
image=$1 head=$2 overlay=$3
stage="$PWD/source-input"
package=$(cat "$stage/package-ready.txt")
[[ "$package" == "$stage/source/build/lib.linux-aarch64-"* && -x "$package/xllm/xllm" ]]
[[ $(cat image/image-ready.txt) == "$image" ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
[[ $(git -C "$stage/source" rev-parse HEAD) == "$head" ]]
[[ $(sha256sum "$stage/applied-overlay.patch" | cut -d ' ' -f 1) == "$overlay" ]]
sha256sum -c "$stage/current-build.sha256" >&2
out=$(mktemp -d "$PWD/package-export.XXXXXX")
(cd "$package" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) >"$out/package-files.sha256"
ionice -c 3 nice -n 15 tar -C "$package" -cf - . | nice -n 15 zstd -q -1 -T1 >"$out/package.tar.zst"
printf '%s\n' "$image" >"$out/image-id.txt"
printf '%s\n' "$head" >"$out/source-head.txt"
printf '%s\n' "$overlay" >"$out/overlay-sha256.txt"
(cd "$out" && sha256sum package.tar.zst package-files.sha256 image-id.txt source-head.txt overlay-sha256.txt) \
  >"$out/transport.sha256"
printf '%s\n' "$out"
EXPORT_PACKAGE
)
[[ "$export_path" == "$peer_stage/package-export."* && "$export_path" =~ ^/data/[[:alnum:]_./-]+$ ]]
stage=$(mktemp -d "$registry/peer-package.XXXXXX")
"${peer[@]}" -n "cd '$export_path' && tar -cf - package.tar.zst package-files.sha256 image-id.txt source-head.txt overlay-sha256.txt transport.sha256" |
  tar -C "$stage" -xf - --no-same-owner --no-same-permissions
(cd "$stage" && sha256sum -c transport.sha256)
mkdir "$stage/package"
ionice -c 3 nice -n 15 tar -I zstd -C "$stage/package" -xf "$stage/package.tar.zst" --no-same-owner --no-same-permissions
(cd "$stage/package" && sha256sum -c --quiet ../package-files.sha256)
[[ $(cat "$stage/image-id.txt") == "$image" && $(cat "$stage/source-head.txt") == "$head" ]]
[[ $(cat "$stage/overlay-sha256.txt") == "$overlay" ]]
[[ -x "$stage/package/xllm/xllm" && -d "$stage/package/xllm_kernel/ascendc_opp/xllm_kernel" ]]
for name in deepseek_v41.py deepseek_v41_engram.py; do
  cmp "$stage/package/xllm/python/models/$name" "$source_stage/source/xllm/python/models/$name"
done
printf '%s\n' "$stage" >"$registry/peer-package-ready.txt.next"
mv -f -- "$registry/peer-package-ready.txt.next" "$registry/peer-package-ready.txt"
