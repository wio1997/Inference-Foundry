#!/usr/bin/env bash
set -euo pipefail

recipient=${1:?Peer host is required}
directory=${2:?Dedicated peer task directory is required}
archive=${3:?Verified compressed Docker archive is required}
terminal=${4:?Terminal-state file is required}
trap 'printf "%s\n" "$?" >"$terminal"' EXIT
[[ "$recipient" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]
[[ "$directory" =~ ^/data/[[:alnum:]_./-]+/task-18-pd-(prefill|decode)\.[[:alnum:]]+$ ]]
[[ $(stat -c %s -- "$archive") == 8766645451 ]]

ssh=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o NumberOfPasswordPrompts=0 -o ConnectTimeout=5 "root@$recipient")
"${ssh[@]}" -n "cd '$directory'; test \"\$(cat vllm-reference-image.exit)\" = 124 && command -v zstd >/dev/null && test ! -e vllm-reference-peer.tar.zst"

ionice -c 3 nice -n 15 python3 -c '
import sys
import time

deadline = time.monotonic()
with open(sys.argv[1], "rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        sys.stdout.buffer.write(block)
        deadline += len(block) / (16 * 1024 * 1024)
        time.sleep(max(0, deadline - time.monotonic()))
' "$archive" | "${ssh[@]}" "cd '$directory'; umask 077; cat > vllm-reference-peer.tar.zst.part"

"${ssh[@]}" "cd '$directory' && bash -s" <<'VERIFY'
set -euo pipefail
printf '%s  %s\n' e6eaef74e880d1f6c5f3d9cb07824ba54e7ba9138ea6757ee14849b19942e84f vllm-reference-peer.tar.zst.part | ionice -c 3 sha256sum -c
mv -- vllm-reference-peer.tar.zst.part vllm-reference-peer.tar.zst
ionice -c 3 nice -n 15 zstd -q -d -c vllm-reference-peer.tar.zst | docker image load -q
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf '%s %s\n' "$image" arm64 > vllm-reference-image.verified
VERIFY
