#!/usr/bin/env bash
set -euo pipefail
umask 077

engine=$(realpath -- "${1:?Verified engine build directory required}")
destination=$(realpath -m -- "${2:?Output package directory required}")
revision=583d5e69182c2958107360246f6301bc94045c0d
tree=874c35959cdcfbf8c838a9739dd833414cf5948b
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c

[[ $(cat "$engine/engine-build.exit") == 0 ]]
[[ $(git -C "$engine/source" rev-parse HEAD 'HEAD^{tree}') == "$revision"$'\n'"$tree" ]]
[[ -z $(git -C "$engine/source" status --porcelain --untracked-files=no) ]]
[[ ! -e "$destination" && ! -L "$destination" ]]
mapfile -t packages < <(find "$engine/source/build" -maxdepth 1 -type d -name 'lib.linux-aarch64-*' -print)
[[ ${#packages[@]} == 1 ]]
source_package=${packages[0]}
(
  cd "$source_package"
  sha256sum --strict --quiet -c "$engine/engine-build.sha256"
)
[[ -x "$source_package/xllm/xllm" ]]
[[ -s "$source_package/xllm_kernel/ascendc_opp/xllm_kernel/op_api/lib/libcust_opapi.so" ]]
[[ -s "$source_package/xllm_kernel/_atb.so" ]]
[[ -s "$source_package/xllm/python/models/deepseek_v41.py" ]]
[[ -s "$source_package/xllm/python/models/deepseek_v41_dspark.py" ]]
readelf -h "$source_package/xllm/xllm" | awk '/Machine:/ {ok = $2 == "AArch64"} END {exit !ok}'

python3 - "$source_package" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve(strict=True)
for path in root.rglob("*"):
    if path.is_symlink():
        if path.readlink().is_absolute() or not path.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"Runtime package contains a non-relocatable link: {path.relative_to(root)}")
PY

pending=$(mktemp -d -- "${destination%/*}/.xllm-a3-pr3011.XXXXXX")
cp --reflink=auto -a "$source_package" "$pending/package"
cp "$engine/engine-build.sha256" "$pending/package-files.sha256"
printf '%s\n' "$revision" >"$pending/source-head.txt"
printf '%s\n' "$tree" >"$pending/source-tree.txt"
printf '%s\n' "$image" >"$pending/image-id.txt"
(
  cd "$pending/package"
  sha256sum --strict --quiet -c ../package-files.sha256
)
mv -T --no-clobber "$pending" "$destination"
[[ ! -e "$pending" ]]
