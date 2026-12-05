#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"

base=$(find "$root/xllm-dsv41-pr2844/source/build" -maxdepth 1 -type d -name 'lib.linux-aarch64-*' -print -quit)
relative=xllm/python/models/deepseek_v41_engram.py
[[ -x "$base/xllm/xllm" && -s "$base/$relative" ]]
original=$(sha256sum "$base/$relative" | cut -d ' ' -f 1)
overlay=$(mktemp -d -- "$root/xllm-pr2844-engram-overlay.XXXXXX")
cp -al -- "$base/." "$overlay/"
cp -p -- "$overlay/$relative" "$overlay/$relative.next"
mv -f -- "$overlay/$relative.next" "$overlay/$relative"
git -C "$overlay" apply --check "$root/eager-gate-row-chunking.patch"
git -C "$overlay" apply "$root/eager-gate-row-chunking.patch"
git -C "$overlay" apply --reverse --check "$root/eager-gate-row-chunking.patch"
[[ $(sha256sum "$base/$relative" | cut -d ' ' -f 1) == "$original" ]]
[[ $(stat -c '%d:%i' "$base/xllm/xllm") == $(stat -c '%d:%i' "$overlay/xllm/xllm") ]]

image=quay.io/jd_xllm/xllm-ai@sha256:e6acda96cbd9db9e7d7100223686513435f175af3f737ab30a9894f84e46641b
docker run --rm --runtime runc --network none --cpus 1 --memory 2g --label task=TASK-18 \
  --security-opt seccomp=unconfined -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -v "$root:$root:ro" --entrypoint python3 "$image" \
  "$root/check_eager_gate_rows.py" "$base/$relative" "$overlay/$relative"

sha256sum "$base/$relative" "$overlay/$relative" > "$overlay/model-source.sha256"
printf '%s\n' "$overlay" > log/active-xllm-engram-overlay.txt.next
mv -f -- log/active-xllm-engram-overlay.txt.next log/active-xllm-engram-overlay.txt
