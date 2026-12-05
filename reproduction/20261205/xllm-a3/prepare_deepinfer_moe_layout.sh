#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
work="$root/deepinfer-pr285"
source_runtime=$(cat "$work/host-runtime-wv-layout-ready.txt")
[[ "$source_runtime" == "$work/host-runtime.wv."* && -s "$source_runtime/wv-layout.sha256" ]]
sha256sum -c "$source_runtime/wv-layout.sha256"
stage=$(mktemp -d -- "$work/host-runtime.moe.XXXXXX")
cp -al "$source_runtime/." "$stage/"
relative=source/deepinfer/model_executor/models/v4_modules/mlp.py
install -m 0644 "$source_runtime/$relative" "$stage/$relative.next"
mv -f -- "$stage/$relative.next" "$stage/$relative"
patch="$root/deepinfer-pr285-a3-host-moe-layout.patch"
git -C "$stage/source" apply --check "$patch"
git -C "$stage/source" apply "$patch"
git -C "$stage/source" apply --reverse --check "$patch"
python3 -m py_compile "$stage/$relative"
sha256sum "$stage/$relative" >"$stage/moe-layout.sha256"
printf '%s\n' "$stage" > "$work/host-runtime-moe-layout-ready.txt.next"
mv -f -- "$work/host-runtime-moe-layout-ready.txt.next" "$work/host-runtime-moe-layout-ready.txt"
