#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=$(realpath -- "$1")
cd "$stage"
exec {guard}>image-relay.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >relay.exit.next; mv -- relay.exit.next relay.exit; }
trap finish EXIT
trap 'exit 143' TERM

image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
test ! -e xllm-arm64.tar.zst
timeout --kill-after=30 1600 docker save "$image" |
    ionice -c 3 nice -n 15 zstd -q -1 -T2 >xllm-arm64.tar.zst.next
mv -- xllm-arm64.tar.zst.next xllm-arm64.tar.zst
ionice -c 3 nice -n 15 sha256sum xllm-arm64.tar.zst >image.sha256.next
mv -- image.sha256.next image.sha256
printf '%s\n' "$image" >exact-image-id.txt
