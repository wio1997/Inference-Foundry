#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
node=${1:?910C peer is required}
peer_parent=${2:?Existing peer task directory is required}
[[ "$node" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ && "$peer_parent" =~ ^/data/[[:alnum:]_./-]+$ ]]
image=sha256:034b1c5d5469c89677ab8540134ba3a101fca05f2839e27748e57ee6bddcd4aa
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
peer=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=5 "root@$node")
destination=$("${peer[@]}" -n "set -e; umask 077; test \"\$(df -B1 --output=avail /data | tail -1)\" -gt \"\$(df -B1 --output=avail /opt | tail -1)\"; mktemp -d '$peer_parent/xllm-official-a3.XXXXXX'")
[[ "$destination" == "$peer_parent/xllm-official-a3."* && "$destination" =~ ^/data/[[:alnum:]_./-]+$ ]]
printf '%s\n' "$destination" >log/active-xllm-official-a3-peer.txt

source_dir=$(mktemp -d reference-images/xllm-official-a3-cann9.3/peer-archive.XXXXXX)
archive="$source_dir/runtime.tar.zst"
ionice -c 3 nice -n 15 docker save "$image" | nice -n 15 zstd -q -1 -T1 >"$archive"
digest=$(sha256sum "$archive" | cut -d ' ' -f 1)
printf '%s  %s\n' "$digest" "$(basename "$archive")" >"$source_dir/runtime.sha256"
"${peer[@]}" "cd '$destination'; umask 077; cat >runtime.tar.zst.next" <"$archive"
"${peer[@]}" "cd '$destination' && bash -s -- '$digest' '$image'" <<'VERIFY'
set -euo pipefail
umask 077
digest=$1 image=$2
printf '%s  %s\n' "$digest" runtime.tar.zst.next | sha256sum -c -
mv -- runtime.tar.zst.next runtime.tar.zst
zstd -q -d -c runtime.tar.zst | docker load
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf '%s\n' "$digest" >verified-archive.sha256
printf '%s\n' "$image" >verified-image-id.txt
VERIFY
