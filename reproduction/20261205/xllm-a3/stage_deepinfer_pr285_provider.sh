#!/usr/bin/env bash
set -euo pipefail

deepinfer=$(realpath -- "${1:?Pinned DeepInfer source directory is required}")
work=$(realpath -m -- "${2:?Build input directory is required}")
vllm_revision=e0e8dc91ce5a5a03f5cd18176bc6f4ec5fd0e4a8
vllm_sha256=776abc629d581b285d32df290b6e99a2f281e374a6553aad67057ed12da12911
catlass_revision=41bf90da655bba3c66d0acd7e00abe33960ecfd6
mkdir -p -- "$work"
cd -- "$work"
exec 9>prepare.lock
flock -n 9
if [[ -f source-ready.txt ]]; then
  cat source-ready.txt
  exit 0
fi

archive="vllm-ascend-$vllm_revision.tar.gz"
if [[ ! -f "$archive" ]]; then
  curl --http1.1 --fail --show-error --silent --location --connect-timeout 12 --max-time 1800 \
    --speed-limit 1024 --speed-time 90 --retry 1 --retry-max-time 1850 \
    "https://codeload.github.com/vllm-project/vllm-ascend/tar.gz/$vllm_revision" -o "$archive.partial"
  printf '%s  %s\n' "$vllm_sha256" "$archive.partial" | sha256sum --check -
  mv -- "$archive.partial" "$archive"
fi
printf '%s  %s\n' "$vllm_sha256" "$archive" | sha256sum --check -

git init -q catlass-pinned
GIT_TERMINAL_PROMPT=0 timeout 180 git -C catlass-pinned -c http.version=HTTP/1.1 fetch \
  --depth=1 --no-tags https://gitcode.com/cann/catlass.git "$catlass_revision"
[[ $(git -C catlass-pinned rev-parse FETCH_HEAD) == "$catlass_revision" ]]

staging=$(mktemp -d -- "$work/patched-source.XXXXXX")
tar -xzf "$archive" -C "$staging"
source="$staging/vllm-ascend-$vllm_revision"
mkdir -p -- "$source/csrc/third_party/catlass"
git -C catlass-pinned archive "$catlass_revision" | tar -x -C "$source/csrc/third_party/catlass"
patches=(community-mc2-context.patch qli-candidate-whitelist.patch qli-prepare-single-output.patch
         smla-packed-community-extension.patch vllm-ascend-w4-combine-capacity.patch)
for patch in "${patches[@]}"; do
  file="$deepinfer/patches/ascend_910c/$patch"
  git -C "$source" apply --check "$file"
  git -C "$source" apply "$file"
  git -C "$source" apply --reverse --check "$file"
done
[[ -f "$source/csrc/build.sh" && -f "$source/setup.py" ]]
printf '%s\n' "$source" > source-ready.txt.next
mv -- source-ready.txt.next source-ready.txt
cat source-ready.txt
