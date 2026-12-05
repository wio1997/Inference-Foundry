#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
node=${1:?Authorized BAAI build peer is required}
source_stage=$(realpath -- "${2:?Prepared latest xLLM source stage is required}")
image_stage=$(realpath -- "${3:?Verified latest A3 image stage is required}")
physical=${4:?Peer physical device to verify is required}
existing=${5:-}
[[ "$node" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ && "$physical" =~ ^[0-7]$ ]]
[[ -z "$existing" || "$existing" =~ ^/data/tiankuan/yxy/task-18-xllm-current-build\.[[:alnum:]]+$ ]]
[[ $(cat "$source_stage/source-ready.txt") == '2437a395e2840fe7bed127babf34f5817d3fe5d6 a48758177f34c8e115c85f0b1ce8b4ddb24729e5' ]]
printf '%s  %s\n' 44f3ca5ed6fddc5c970b4866179095dd646ab4fe875fe4935696ea3c6a7f2f22 \
  "$image_stage/dir/manifest.json" | sha256sum -c -
[[ -s "$image_stage/image-verified.json" ]]

peer=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=5 -o Compression=no "root@$node")
destination=$("${peer[@]}" "bash -s -- '$physical' '$existing'" <<'PEER_PREFLIGHT'
set -euo pipefail
umask 077
physical=$1
logical=$((2 * physical))
test "$(df -B1 --output=avail /data | tail -1)" -gt "$(df -B1 --output=avail /opt | tail -1)"
pool=/data/tiankuan/wio/a3-pool/.control/pool-device-locks
legacy=/data/tiankuan/a3-pool/.control/locks
[[ -f "$pool/$logical" && -f "$pool/$((logical + 1))" ]]
[[ -f "$legacy/device-$logical.lock" && -f "$legacy/device-$((logical + 1)).lock" ]]
snapshot=$(timeout 15 npu-smi info)
grep -Eq "No running processes found in NPU $physical[[:space:]]*\|" <<<"$snapshot"
mkdir -p /data/tiankuan/yxy
destination=$2
if [[ -z "$destination" ]]; then
  destination=$(mktemp -d /data/tiankuan/yxy/task-18-xllm-current-build.XXXXXX)
  mkdir "$destination/source-input" "$destination/image"
else
  [[ -d "$destination/source-input" && -d "$destination/image" &&
     ! -e "$destination/source-input/stage.pid" && ! -e "$destination/image/manifest.pinned.json" ]]
fi
printf '%s\n' "$destination"
PEER_PREFLIGHT
)
[[ "$destination" =~ ^/data/tiankuan/yxy/task-18-xllm-current-build\.[[:alnum:]]+$ ]]
printf '%s\n' "$destination" >log/active-xllm-a3-current-build-peer.txt

tar -cf - acquire_910c_node.sh run_xllm_a3_current_build.sh -C "$image_stage" stage_xllm_a3_current_image.sh |
  "${peer[@]}" "tar -xf - -C '$destination' --no-same-owner --no-same-permissions"
ionice -c 3 nice -n 15 tar -cf - -C "$source_stage" \
  source.tar.gz upstream.commit root-gitlinks.txt serving-modules.tar patches.sha256 \
  deepseek-v41-a3-engram-uva.patch xllm-a3-current-engram-gate-chunking.patch \
  stage-source-root-and-offline.sh restore_xllm_a3_serving_packs.py.offline |
  "${peer[@]}" "ionice -c 3 nice -n 15 tar -xf - -C '$destination/source-input' --no-same-owner --no-same-permissions"

"${peer[@]}" "cd '$destination/source-input' && bash -s" <<'PEER_SOURCE'
set -euo pipefail
nohup bash -c '
  set +e
  ionice -c 3 nice -n 15 bash stage-source-root-and-offline.sh "$PWD" "$PWD" root-only &&
    ionice -c 3 nice -n 15 python3 restore_xllm_a3_serving_packs.py.offline source serving-modules.tar d6d22d9013898b183258de3c376dc16ca5141eefb30dd6bcfaa2894aeb4a6d4f &&
    ionice -c 3 nice -n 15 bash stage-source-root-and-offline.sh "$PWD" "$PWD" offline
  status=$?
  printf "%s\n" "$status" >stage.exit.next
  mv -f stage.exit.next stage.exit
  exit "$status"
' </dev/null >stage.log 2>&1 &
printf '%s\n' "$!" >stage.pid
PEER_SOURCE

ionice -c 3 nice -n 15 tar -cf - -C "$image_stage" manifest.pinned.json dir |
  "${peer[@]}" "ionice -c 3 nice -n 15 tar -xf - -C '$destination/image' --no-same-owner --no-same-permissions"
"${peer[@]}" "cd '$destination' && ionice -c 3 nice -n 15 bash stage_xllm_a3_current_image.sh '$destination/image' verify"
