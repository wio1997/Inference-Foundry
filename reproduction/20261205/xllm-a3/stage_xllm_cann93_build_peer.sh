#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
node=${1:?910C build peer is required}
image_stage=${2:?Peer image receipt directory is required}
pool=${3:?Peer shared device lock directory is required}
legacy=${4:?Peer legacy device lock directory is required}
[[ "$node" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]
for dir in "$root" "$image_stage" "$pool" "$legacy"; do [[ "$dir" =~ ^/data/[[:alnum:]_./-]+$ ]]; done

registry=reference-images/xllm-official-a3-cann9.3
candidate=$(cat "$registry/source-staged.txt")
[[ "$candidate" == "$root/xllm-a3-cann93-source."* && -s "$candidate/vendor-ready.txt" ]]
common_git=$(git -C "$candidate" rev-parse --path-format=absolute --git-common-dir)
[[ "$common_git" == "$root/"* && -d "$common_git/objects" ]]
source_head=$(git -C "$candidate" rev-parse HEAD)
[[ "$source_head" =~ ^[0-9a-f]{40}$ ]]
sha256sum -c "$candidate/replay-hc-source.sha256"
grep -F 'deepseek_v41_engram.py' "$candidate/model-source.sha256" | sha256sum -c

exec {snapshot_fd}<>log/xllm-cann93-native-build.lock
flock -s -n "$snapshot_fd"
bundle=$(mktemp -d -- "$registry/peer-build-archive.XXXXXX")
python3 list_xllm_git_alternates.py "$root" "$candidate" "$common_git" >"$bundle/git-alternates.txt"
mapfile -t object_dirs <"$bundle/git-alternates.txt"
archive="$bundle/source.tar.zst"
ionice -c 3 nice -n 15 tar -cf - -- \
  "${candidate#"$root"/}" "${common_git#"$root"/}" "${object_dirs[@]}" "$registry/source-staged.txt" \
  log/xllm-official-a3-image-preflight.json cann91-cust-opapi-include.patch \
  xllm-cann93-explicit-build-platform.patch acquire_910c_node.sh run_xllm_cann93_build.sh \
  isolate_xllm_cann93_op_registry.py |
  nice -n 15 zstd -q -1 -T1 >"$archive"
exec {snapshot_fd}>&-
digest=$(sha256sum "$archive" | cut -d ' ' -f 1)
printf '%s  %s\n' "$digest" source.tar.zst >"$bundle/source.sha256"

peer=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=5 "root@$node")
"${peer[@]}" -n "set -e; umask 077; test -d '$image_stage'; test -f '$pool/15'; test -f '$legacy/device-15.lock'; mkdir -m 0700 '$root'"
"${peer[@]}" "cd '$root'; umask 077; cat >source.tar.zst.next" <"$archive"
"${peer[@]}" "cd '$root' && bash -s -- '$digest' '$source_head' '$image_stage' '$pool' '$legacy'" <<'VERIFY'
set -euo pipefail
umask 077
digest=$1 head=$2 image_stage=$3 pool=$4 legacy=$5
printf '%s  %s\n' "$digest" source.tar.zst.next | sha256sum -c -
mv -- source.tar.zst.next source.tar.zst
tar -I zstd -xf source.tar.zst --no-same-owner --no-same-permissions
candidate=$(cat reference-images/xllm-official-a3-cann9.3/source-staged.txt)
[[ "$candidate" == "$PWD/xllm-a3-cann93-source."* && $(git -C "$candidate" rev-parse HEAD) == "$head" ]]
git -C "$candidate" status --porcelain=v2 --untracked-files=no >/dev/null
sha256sum -c "$candidate/replay-hc-source.sha256"
grep -F 'deepseek_v41_engram.py' "$candidate/model-source.sha256" | sha256sum -c
object_count=$(find "$candidate/xllm-kernel/build" -type f -name '*.o' -printf x | wc -c)
((object_count > 0))
printf '%s\n' "$digest" >log/peer-cann93-source.sha256
printf '%s\n' "$object_count" >log/peer-cann93-cached-objects.txt

TASK18_LEGACY_NPU_LOCK_DIR="$legacy" nohup bash -c '
  set -uo pipefail
  finish() { rc=$?; printf "%s\n" "$rc" >log/peer-cann93-device-build.exit; }
  trap finish EXIT
  trap "exit 143" TERM
  deadline=$((SECONDS + 4200))
  until [[ -s "$1/verified-image-id.txt" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 20
  done
  [[ $(cat "$1/verified-image-id.txt") == sha256:034b1c5d5469c89677ab8540134ba3a101fca05f2839e27748e57ee6bddcd4aa ]] || exit 76
  timeout --kill-after=45 16500 bash run_xllm_cann93_build.sh "$2" peer
' _ "$image_stage" "$pool" >log/peer-cann93-device-build.log 2>&1 </dev/null &
printf '%s\n' "$!" >log/peer-cann93-device-build.pid
printf 'CANN 9.3 peer build queued with %s cached objects and PID %s\n' "$object_count" "$!"
VERIFY
