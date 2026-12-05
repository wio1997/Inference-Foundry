#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
peer=${1:?A verified benchmark-cluster peer is required}
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
output="$root/reference-images/vllm-v0.32.0rc1-a3-peer"
mkdir -p -- "$output"

deadline=$((SECONDS + 25000))
for marker in log/xllm-mc2-tile-1024-queue.exit log/xllm-smoke-pr2844.exit log/xllm-aisbench-pr2844.exit; do
  until [[ -s "$marker" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 30
  done
done

if [[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image" 2>/dev/null || true) == "$image arm64" ]]; then
  printf '%s\n' 'The exact reference image is already available on the measurement host.'
  exit 0
fi
file="$output/reference-docker.tar.zst"
if [[ -s "$file" ]]; then
  printf '%s\n' "$file"
  exit 0
fi

sample=$(mktemp -- "$output/reference-docker.tar.zst.partial.XXXXXX")
timeout 3600 ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 "$peer" bash -s -- "$image" > "$sample" <<'PEER'
set -euo pipefail
image=$1
expected="$image arm64"
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$expected" ]]
if ps -eo comm,args | awk '$1 !~ /^(awk|bash|sh)$/ && /[a]is_bench|[r]un_benchmark|[m]sprof/ { found = 1 } END { exit !found }'; then
  printf '%s\n' 'Peer has an active benchmark or profiler.' >&2
  exit 73
fi
ionice -c3 nice -n 19 docker image save "$image" | nice -n 19 python3 -c '
import sys, time

rate = 32 * (1 << 20)
expected = time.monotonic()
while True:
    chunk = sys.stdin.buffer.read(1 << 20)
    if not chunk:
        break
    expected += len(chunk) / rate
    time.sleep(max(0, expected - time.monotonic()))
    sys.stdout.buffer.write(chunk)
' | nice -n 19 zstd -1 -T1 -q -c
PEER
ionice -c3 nice -n 19 zstd -q -t -- "$sample"
mv -- "$sample" "$file"
ionice -c3 nice -n 19 sha256sum -- "$file" > "$output/archive.sha256"
printf '%s\n' "$file"
