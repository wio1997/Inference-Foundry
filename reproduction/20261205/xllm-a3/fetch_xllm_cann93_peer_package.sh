#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
node=${1:?Peer build host is required}
phase=${2:-peer-cann93-device-build-single}
[[ "$node" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ && "$root" =~ ^/data/[[:alnum:]_./-]+$ ]]
[[ "$phase" == peer-cann93-device-build-single || "$phase" == peer-cann93-device-build-registry ]]
registry=reference-images/xllm-official-a3-cann9.3
candidate=$(cat "$registry/source-staged.txt")
source_head=$(git -C "$candidate" rev-parse HEAD)
peer=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=5 "root@$node")
image=sha256:034b1c5d5469c89677ab8540134ba3a101fca05f2839e27748e57ee6bddcd4aa

deadline=$((SECONDS + 18500))
until status=$("${peer[@]}" -n "cd '$root' && cat 'log/$phase.exit'" 2>/dev/null) && [[ "$status" =~ ^[0-9]+$ ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 30
done
if [[ "$status" != 0 ]]; then
  printf 'Peer build exited with status %s\n' "$status" >&2
  exit "$status"
fi

export_path=$("${peer[@]}" "cd '$root' && bash -s -- '$source_head' '$image'" <<'EXPORT'
set -euo pipefail
umask 077
head=$1 image=$2
registry=reference-images/xllm-official-a3-cann9.3
candidate=$(cat "$registry/source-staged.txt")
package=$(cat "$registry/package-ready.txt")
[[ $(git -C "$candidate" rev-parse HEAD) == "$head" ]]
[[ "$package" == "$candidate/build/lib.linux-aarch64-"* && -x "$package/xllm/xllm" ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
sha256sum -c "$candidate/cann93-build.sha256" >&2
asset=$(mktemp -d "$PWD/$registry/peer-package-export.XXXXXX")
(cd -- "$package" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) >"$asset/package-files.sha256"
ionice -c 3 nice -n 15 tar -C "$package" -cf - . | nice -n 15 zstd -q -1 -T1 >"$asset/package.tar.zst"
(cd -- "$asset" && sha256sum package.tar.zst package-files.sha256) >"$asset/transport.sha256"
printf '%s\n' "$asset"
EXPORT
)
[[ "$export_path" == "$root/$registry/peer-package-export."* && "$export_path" =~ ^/data/[[:alnum:]_./-]+$ ]]
stage=$(mktemp -d "$root/$registry/peer-package.XXXXXX")
"${peer[@]}" -n "cd '$export_path' && tar -cf - package.tar.zst package-files.sha256 transport.sha256" | tar -C "$stage" -xf -
(cd -- "$stage" && sha256sum -c transport.sha256)
mkdir "$stage/package"
tar -I zstd -C "$stage/package" -xf "$stage/package.tar.zst" --no-same-owner --no-same-permissions
(cd -- "$stage/package" && sha256sum -c --quiet ../package-files.sha256)
[[ -x "$stage/package/xllm/xllm" ]]
[[ $(sha256sum "$stage/package/xllm/python/models/deepseek_v41.py" | cut -d ' ' -f 1) == $(cut -d ' ' -f 1 "$candidate/replay-hc-source.sha256") ]]
printf '%s\n' "$source_head" >"$stage/source-head.txt"
printf '%s\n' "$image" >"$stage/image-id.txt"
printf '%s\n' "$stage" >"$registry/peer-package-ready.txt.next"
mv -f -- "$registry/peer-package-ready.txt.next" "$registry/peer-package-ready.txt"
