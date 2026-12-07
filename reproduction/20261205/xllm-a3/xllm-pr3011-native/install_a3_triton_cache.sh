#!/usr/bin/env bash
set -euo pipefail
umask 077

engine=$(realpath -- "${1:?Existing native engine stage required}")
assets=$(realpath -- "${2:?Verified on-device Triton bundle required}")
revision=583d5e69182c2958107360246f6301bc94045c0d
tree=874c35959cdcfbf8c838a9739dd833414cf5948b
[[ $(git -C "$engine/source" rev-parse HEAD 'HEAD^{tree}') == "$revision"$'\n'"$tree" ]]
[[ $(cat "$engine/engine-build.exit") == 1 ]]
exec {guard}>"$engine/engine-build.lock"
flock -n "$guard"
(
    cd "$assets"
    sha256sum --strict --quiet -c binary.sha256
)
test -s "$assets/binary/.cache_fingerprint"
mapfile -t builds < <(find "$engine/source/build" -maxdepth 1 -type d -name 'cmake.linux-aarch64-*' -print)
[[ ${#builds[@]} == 1 && -s "${builds[0]}/CMakeCache.txt" ]]
destination="${builds[0]}/xllm-kernel/triton_npu"
mkdir -p "$destination"
[[ ! -e "$destination/binary" && ! -L "$destination/binary" ]]
pending=$(mktemp -d "$destination/.compiled-triton.XXXXXX")
cp -a "$assets/binary" "$pending/"
(
    cd "$pending"
    sha256sum --strict --quiet -c "$assets/binary.sha256"
)
mv -T --no-clobber "$pending/binary" "$destination/binary"
rmdir "$pending"
sha256sum "$assets/binary.sha256" "$destination/binary/.cache_fingerprint"
