#!/usr/bin/env bash
set -euo pipefail

: "${XLLM_TASK_ROOT:?Directory containing the staged sources and original checkout}"
stage="$XLLM_TASK_ROOT/xllm-dsv41-pr2844"
source="$stage/source"
original="$XLLM_TASK_ROOT/source-tree"

[[ -s "$stage/source-ready" ]]

restore_ref() {
  local directory=$1 pin=$2
  git -C "$directory" cat-file -e "$pin^{commit}"
  git -C "$directory" update-ref --no-deref HEAD "$pin"
  git -C "$directory" read-tree "$pin"
  [[ "$(git -C "$directory" rev-parse HEAD)" = "$pin" ]]
}

fetch_tree() {
  local directory=$1 pin=$2 origin=$3 ref=${4:-$2}
  git -C "$directory" config http.version HTTP/1.1
  if ! GIT_NO_LAZY_FETCH=1 git -C "$directory" cat-file -e "$pin^{commit}" 2>/dev/null; then
    git -C "$directory" config remote.pinned-source.url "$origin"
    git -C "$directory" config remote.pinned-source.promisor true
    git -C "$directory" config remote.pinned-source.partialclonefilter blob:none
    timeout 180 git -C "$directory" -c http.version=HTTP/1.1 -c protocol.version=2 \
      fetch --no-tags --no-recurse-submodules --depth=1 --filter=blob:none pinned-source "$ref"
    [[ "$(git -C "$directory" rev-parse FETCH_HEAD)" = "$pin" ]]
  fi
  python3 "$XLLM_TASK_ROOT/fill_archive_git_objects.py" "$directory" "$pin"
  restore_ref "$directory" "$pin"
}

reuse_tree() {
  local cached=$1 directory=$2 pin=$3 existing_git
  [[ "$(git -C "$cached" rev-parse HEAD)" = "$pin" ]]
  existing_git=$(git -C "$cached" rev-parse --absolute-git-dir)
  git -C "$directory" init -q
  printf '%s\n' "$existing_git/objects" > "$directory/.git/objects/info/alternates"
  restore_ref "$directory" "$pin"
}

ops="$source/third_party/xllm_ops"
fla="$source/xllm-kernel/third_party/flash-linear-attention-npu"
if [[ ! -e "$source/.git" ]]; then
  git init --separate-git-dir "$stage/git-main" -q "$source"
fi
[[ "$(git -C "$source" rev-parse --absolute-git-dir)" = "$stage/git-main" ]]
git -C "$ops" init -q
git -C "$fla" init -q
fetch_tree "$source" 217832057ee9875124bdb4f09bb7837378b20ef5 https://github.com/xLLM-AI/xllm.git refs/pull/2844/head &
root_fetch=$!
fetch_tree "$ops" 8bd2b014c38fec33ecf14dd33e05e8ad792ec5c8 https://github.com/xLLM-AI/xllm-ops.git &
ops_fetch=$!
fetch_tree "$fla" 36e67d2decea70745554f7aebf9a6a29e9168a91 https://github.com/flashserve/flash-linear-attention-npu.git &
fla_fetch=$!

status=0
for fetch in "$root_fetch" "$ops_fetch" "$fla_fetch"; do
  wait "$fetch" || status=1
done
((status == 0))

while IFS=$'\t' read -r module pin; do
  [[ "$pin" =~ ^[0-9a-f]{40}$ ]]
  expected=$(git -C "$source" ls-tree HEAD -- "$module" | awk '$1 == "160000" { print $3 }')
  [[ "$expected" = "$pin" ]]
  case "$module" in
    third_party/xllm_ops|xllm-kernel/third_party/flash-linear-attention-npu) continue ;;
  esac
  reuse_tree "$original/$module" "$source/$module" "$pin"
done < "$stage/submodules.tsv"

for module in catlass pto-isa flash-linear-attention-npu; do
  expected=$(git -C "$ops" ls-tree HEAD -- "third_party/$module" | awk '$1 == "160000" { print $3 }')
  [[ "$expected" =~ ^[0-9a-f]{40}$ ]]
  reuse_tree "$source/xllm-kernel/third_party/$module" "$ops/third_party/$module" "$expected"
done
expected=$(git -C "$ops" ls-tree HEAD -- third_party/ops-transformer | awk '$1 == "160000" { print $3 }')
[[ "$expected" =~ ^[0-9a-f]{40}$ ]]
[[ "$(git -C "$ops/third_party/ops-transformer" rev-parse HEAD)" = "$expected" ]]

git -C "$source" submodule init
git -C "$ops" submodule init
for parent in third_party/Mooncake third_party/cpprestsdk; do
  while read -r mode type pin module; do
    [[ "$mode" = 160000 && "$type" = commit && "$pin" =~ ^[0-9a-f]{40}$ ]]
    reuse_tree "$original/$parent/$module" "$source/$parent/$module" "$pin"
  done < <(git -C "$source/$parent" ls-tree -r HEAD | awk '$1 == "160000"')
  git -C "$source/$parent" submodule init
done
git -C "$source" submodule status --recursive | tee "$stage/verified-submodule-status.txt"
awk '$1 ~ /^[-+U]/ && $2 !~ /(^|\/)catlass\// { print > "/dev/stderr"; rejected=1 } END { exit rejected }' \
  "$stage/verified-submodule-status.txt"
date -Iseconds > "$stage/git-verified"
