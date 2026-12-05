#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
node=${1:?Trusted 910C peer address is required}
destination=${2:?Existing peer staging directory is required}
[[ "$node" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]
[[ "$destination" =~ ^/[[:alnum:]_./-]+/task-18-xllm-current-relay\.[[:alnum:]]+$ ]]
peer=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 "root@$node")
image_id=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
source_head=2437a395e2840fe7bed127babf34f5817d3fe5d6
registry="$root/reference-images/xllm-official-a3-current"
image_stage=$(cat log/active-xllm-a3-current-image.txt)
package_stage=$(cat "$registry/peer-package-ready.txt")
source_stage=$(cat log/xllm-a3-current-source-resolution.path)
[[ "$image_stage" == "$root/xllm-a3-current-image."* && -s "$image_stage/image-verified.json" ]]
[[ "$package_stage" == "$registry/peer-package."* && "$source_stage" == "$root/xllm-a3-current-archive."* ]]
[[ $(cat "$image_stage/image-ready.txt") == "$image_id" && $(cat "$package_stage/image-id.txt") == "$image_id" ]]
[[ $(cat "$package_stage/source-head.txt") == "$source_head" && $(git -C "$source_stage/source" rev-parse HEAD) == "$source_head" ]]
[[ $(cat "$package_stage/overlay-sha256.txt") == "$(sha256sum "$source_stage/applied-overlay.patch" | cut -d ' ' -f 1)" ]]

"${peer[@]}" "cd '$destination' && mkdir -m 700 image runtime-pkg log"
ionice -c 3 nice -n 15 tar -C "$image_stage" -cf - dir manifest.pinned.json stage_xllm_a3_current_image.sh |
  "${peer[@]}" "cd '$destination/image' && ionice -c 3 nice -n 15 tar -xf - --no-same-owner --no-same-permissions"
ionice -c 3 nice -n 15 tar -C "$package_stage" -cf - package.tar.zst package-files.sha256 image-id.txt source-head.txt overlay-sha256.txt transport.sha256 |
  "${peer[@]}" "cd '$destination/runtime-pkg' && ionice -c 3 nice -n 15 tar -xf - --no-same-owner --no-same-permissions"
tar -cf - acquire_910c_node.sh run_xllm_cann93_bench.sh launch_xllm_pr2844_ranks.sh prepare_xllm_context.py |
  "${peer[@]}" "cd '$destination' && tar -xf - --no-same-owner --no-same-permissions"
"${peer[@]}" "cd '$destination' && bash -s" <<'VERIFY_RELAY'
set -euo pipefail
umask 077
ionice -c 3 nice -n 15 bash image/stage_xllm_a3_current_image.sh "$PWD/image" verify
(
  cd runtime-pkg
  ionice -c 3 nice -n 15 sha256sum -c transport.sha256
  mkdir package
  ionice -c 3 nice -n 15 tar -I zstd -C package -xf package.tar.zst --no-same-owner --no-same-permissions
  cd package
  ionice -c 3 nice -n 15 sha256sum -c --quiet ../package-files.sha256
  test -x xllm/xllm
)
printf '%s\n' "$(date -Iseconds)" >log/relay-verified.txt.next
mv -- log/relay-verified.txt.next log/relay-verified.txt
VERIFY_RELAY
