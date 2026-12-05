#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Verified xLLM peer build directory is required}")
archive=$(realpath -- "${2:?Verified dependency archive is required}")
digest=${3:?Dependency archive SHA-256 is required}
[[ "$digest" =~ ^[0-9a-f]{64}$ ]]
checkout="$stage/source-input/source"
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(cat "$stage/image/image-ready.txt") == "$image" ]]
[[ $(git -C "$checkout" rev-parse HEAD) == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -

exec {offline_fd}>"$stage/rust-offline.lock"
flock -n "$offline_fd"
mapfile -t build_dirs < <(find "$checkout/build" -maxdepth 1 -type d -name 'cmake.linux-aarch64-*')
[[ ${#build_dirs[@]} == 1 ]]
build=${build_dirs[0]}
cache=$(mktemp -d "$checkout/build/task18-cargo-offline.XXXXXX")
tar -xzf "$archive" -C "$cache" --no-same-owner --no-same-permissions
(cd "$cache" && sha256sum -c bundle.sha256)
mkdir "$cache/home"
cat >"$cache/home/config.toml" <<CARGO
[source.crates-io]
replace-with = "task18-vendored"
[source.task18-vendored]
directory = "$cache/vendor"
[net]
offline = true
CARGO

safetensors=xllm/core/framework/state_dict/safetensors
tokenizers=xllm/core/framework/tokenizer/tokenizers
for crate in "$safetensors" "$tokenizers"; do
  name=${crate##*/}
  printf '%s  %s\n' "$(cat "$cache/$name.manifest.sha256")" "$checkout/$crate/Cargo.toml" | sha256sum -c -
  if [[ -e "$checkout/$crate/Cargo.lock" ]]; then
    cmp -- "$checkout/$crate/Cargo.lock" "$cache/$name.Cargo.lock"
  else
    install -m 0644 -- "$cache/$name.Cargo.lock" "$checkout/$crate/Cargo.lock"
  fi
done

timeout --kill-after=10 1800 docker run --rm --runtime=runc --security-opt seccomp=unconfined \
  --network=none --cpus=8 --memory=12g --label task=TASK-18 -v "$checkout:$checkout" -w "$checkout" \
  -e "CARGO_HOME=$cache/home" -e CARGO_BUILD_JOBS=8 --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann/set_env.sh
    build=$1
    shift
    for crate in "$@"; do
      CARGO_TARGET_DIR="$build/$crate" /usr/bin/cargo build --locked --offline \
        --manifest-path "$PWD/$crate/Cargo.toml" --target aarch64-unknown-linux-gnu --release
    done
  ' _ "$build" "$safetensors" "$tokenizers"

sha256sum "$build/$safetensors/aarch64-unknown-linux-gnu/release/librust_safetensors.a" \
  "$build/$tokenizers/aarch64-unknown-linux-gnu/release/librust_tokenizers.a" >"$stage/rust-offline.sha256.next"
mv -f "$stage/rust-offline.sha256.next" "$stage/rust-offline.sha256"
printf '%s\n' "$cache/home" >"$stage/source-input/rust-cargo-home.txt.next"
mv -f "$stage/source-input/rust-cargo-home.txt.next" "$stage/source-input/rust-cargo-home.txt"
