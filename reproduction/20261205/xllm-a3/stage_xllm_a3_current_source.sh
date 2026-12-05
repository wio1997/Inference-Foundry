#!/usr/bin/env bash
set -euo pipefail
umask 077

destination=${1:?Private source staging directory is required}
patches=${2:?Directory containing the verified patches is required}
mode=${3:-network}
[[ "$mode" == network || "$mode" == offline || "$mode" == root-only ]]
revision=2437a395e2840fe7bed127babf34f5817d3fe5d6
tree=a48758177f34c8e115c85f0b1ce8b4ddb24729e5
patches=$(realpath -- "$patches")
destination=$(realpath -- "$destination")
cd -- "$destination"

(cd -- "$patches" && sha256sum -c patches.sha256)
[[ ! -e source-ready.txt ]]
git init -q source
cd source
export GIT_TERMINAL_PROMPT=0
if [[ "$mode" == offline ]]; then
  [[ -s "$destination/serving-packs-ready.json" ]]
elif [[ -s "$destination/source.tar.gz" ]]; then
  printf '%s  %s\n' aea1b5d0a535b9e50e823e0b8957fcd5a3fc89bde41a55a80391dfc93adfc49f \
    "$destination/source.tar.gz" | sha256sum -c -
  [[ $(git hash-object -t commit "$destination/upstream.commit") == "$revision" ]]
  tar -xzf "$destination/source.tar.gz" --strip-components=1 --no-same-owner --no-same-permissions
  git -c core.filemode=true add -f -A -- .
  while read -r commit path; do
    git update-index --add --cacheinfo "160000,$commit,$path"
  done <"$destination/root-gitlinks.txt"
  [[ $(git write-tree) == "$tree" ]]
  [[ $(git hash-object -w -t commit "$destination/upstream.commit") == "$revision" ]]
  printf '%s\n' "$revision" >.git/shallow
elif [[ "$mode" == root-only ]]; then
  printf 'A verified Codeload archive is required for root-only staging\n' >&2
  exit 75
elif ! timeout --kill-after=10 600 git -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=45 \
    fetch --depth=1 --no-tags https://github.com/xLLM-AI/xllm.git "$revision"; then
  timeout --kill-after=10 360 git -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=35 \
    fetch --depth=1 --no-tags https://gitcode.com/xLLM-AI/xllm.git "$revision"
fi
[[ $(git rev-parse "$revision^{commit}") == "$revision" && $(git rev-parse "$revision^{tree}") == "$tree" ]]
git checkout --detach "$revision"
git config remote.origin.url https://github.com/xLLM-AI/xllm.git
if [[ "$mode" == root-only ]]; then
  git fsck --connectivity-only --no-dangling
  exit 0
fi
if [[ "$mode" == network ]]; then
  timeout --kill-after=10 900 bash -c '
  set -e
  export GIT_CONFIG_COUNT=3
  export GIT_CONFIG_KEY_0=http.version GIT_CONFIG_VALUE_0=HTTP/1.1
  export GIT_CONFIG_KEY_1=http.lowSpeedLimit GIT_CONFIG_VALUE_1=1024
  export GIT_CONFIG_KEY_2=http.lowSpeedTime GIT_CONFIG_VALUE_2=45
  git submodule update --init --depth=1 --jobs=3
  git submodule foreach --quiet '"'"'
    if [ "$sm_path" != xllm-kernel/third_party/catlass ]; then
      git submodule update --init --recursive --depth=1 --jobs=3
    fi
  '"'"'
'
fi
git submodule status --recursive >"$destination/gitlinks.txt"
# Match the upstream serving build's CATLASS include-tree exception.
awk '$2 !~ /^xllm-kernel\/third_party\/catlass\// {
  checked++
  if (substr($0,1,1) != " ") bad=1
} END { exit(bad || checked==0) }' "$destination/gitlinks.txt"
git fsck --connectivity-only --no-dangling

for patch in deepseek-v41-a3-engram-uva.patch xllm-a3-current-engram-gate-chunking.patch; do
  git apply --check "$patches/$patch"
  git apply "$patches/$patch"
done
git add --intent-to-add -- xllm/python/models/deepseek_v41_engram_uva.py \
  xllm/python/models/deepseek_v41_engram_uva_kernel.py
git diff --check
python3 -m py_compile xllm/python/models/deepseek_v41.py xllm/python/models/deepseek_v41_engram.py \
  xllm/python/models/deepseek_v41_engram_uva.py xllm/python/models/deepseek_v41_engram_uva_kernel.py
git diff --binary >"$destination/applied-overlay.patch"
printf '%s %s\n' "$revision" "$tree" >"$destination/source-ready.txt.next"
mv -f -- "$destination/source-ready.txt.next" "$destination/source-ready.txt"
