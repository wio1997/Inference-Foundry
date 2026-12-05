#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
source_marker="$root/deepinfer-pr285/provider-inputs/source-ready.txt"
sources=$(cat -- "$source_marker")
[[ "$sources" == "$root/deepinfer-pr285/provider-inputs/"* && -s "$sources/csrc/build.sh" ]]

deadline=$((SECONDS + 50000))
until [[ -s log/vllm-reference-single.exit ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 40
done
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]

build=$(mktemp -d -- "$root/deepinfer-pr285/operator-build.XXXXXX")
cp -a -- "$sources/." "$build/"
printf '%s\n' "$build" > log/active-deepinfer-pr285-operator-build.txt
docker run --rm --runtime runc --network host --cpus 12 --memory 64g --label task=TASK-18 \
  --security-opt seccomp=unconfined -e http_proxy -e https_proxy -e no_proxy -e NO_PROXY \
  -e MAX_JOBS=8 -v "$build:$build" -w "$build/csrc" --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann-9.2.1/set_env.sh
    test "$(uname -m)" = aarch64
    command -v cmake
    command -v g++
    command -v bisheng
    cmake --version
    ops=dispatch_ffn_combine,hc_post,hc_pre,quant_lightning_indexer_v2
    ops+=,sparse_flash_mla,sparse_flash_mla_metadata,sparse_flash_mla_packed,sparse_flash_mla_packed_metadata
    exec bash build.sh --pkg --soc=ascend910_93 --ops="$ops" --cann_3rd_lib_path="$PWD/third_party" -j8
  '
mapfile -t packages < <(find "$build/csrc/build_out" -type f -name '*.run' -print | sort)
[[ ${#packages[@]} -gt 0 ]]
sha256sum "${packages[@]}" > "$build/operator-archives.sha256"
