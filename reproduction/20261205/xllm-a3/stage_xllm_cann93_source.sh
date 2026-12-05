#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
pin=217832057ee9875124bdb4f09bb7837378b20ef5
original="$root/xllm-dsv41-pr2844/source"
[[ $(git -C "$original" rev-parse HEAD) == "$pin" ]]
inputs="$root/reference-images/xllm-official-a3-cann9.3"
mkdir -p -- "$inputs"
patch="$inputs/xllm-cann93-pr2964.patch"
expected=42a7d158dc0e44bc452b28c501f21a0fc3390ed99c9db209857d78417290cdb3
if [[ ! -s "$patch" ]]; then
  curl --http1.1 --fail --silent --show-error --location --retry 2 --retry-delay 1 --connect-timeout 8 --max-time 30 \
    'https://patch-diff.githubusercontent.com/raw/xLLM-AI/xllm/pull/2964.patch' -o "$patch.part"
  printf '%s  %s\n' "$expected" "$patch.part" | sha256sum -c
  mv -- "$patch.part" "$patch"
fi
printf '%s  %s\n' "$expected" "$patch" | sha256sum -c

candidate=$(mktemp -d "$root/xllm-a3-cann93-source.XXXXXX")
GIT_NO_LAZY_FETCH=1 git -C "$original" worktree add --detach "$candidate" "$pin"
GIT_COMMITTER_NAME='TASK-18 source staging' GIT_COMMITTER_EMAIL='task18@users.noreply.github.com' \
  git -C "$candidate" am "$patch"
[[ $(git -C "$candidate" rev-list --count "$pin..HEAD") == 8 ]]
[[ ! -e "$candidate/tests/python/test_npu_mega_moe.py" ]]
git -C "$candidate" diff --check "$pin" HEAD

for local_patch in eager-gate-row-chunking.patch xllm-prefill-mc2-tile-limit.patch; do
  git -C "$candidate" apply --check "$root/$local_patch"
  git -C "$candidate" apply "$root/$local_patch"
  git -C "$candidate" apply --reverse --check "$root/$local_patch"
done
git -C "$candidate" diff --check
python3 -m py_compile "$candidate/xllm/python/models/deepseek_v4.py" "$candidate/xllm/python/models/deepseek_v41_engram.py"
git -C "$candidate" ls-tree -r HEAD > "$candidate/pinned-worktree-tree.txt"
sha256sum "$candidate/xllm/python/models/deepseek_v4.py" "$candidate/xllm/python/models/deepseek_v41_engram.py" > "$candidate/model-source.sha256"
printf '%s\n' "$candidate" > "$inputs/source-staged.txt.next"
mv -f -- "$inputs/source-staged.txt.next" "$inputs/source-staged.txt"
