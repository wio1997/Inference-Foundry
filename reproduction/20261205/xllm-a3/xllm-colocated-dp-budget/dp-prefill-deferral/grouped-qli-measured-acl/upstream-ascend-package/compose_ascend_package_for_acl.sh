#!/usr/bin/env bash
set -euo pipefail
umask 077

repo=$(realpath -- "$1")
stage=$(realpath -- "$2")
patches=$(realpath -- "$3")
unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_INDEX_FILE
base=2437a395e2840fe7bed127babf34f5817d3fe5d6
package=169c53edda45f77821d510711ec5b5ece581b70d
git -C "$repo" merge-base --is-ancestor "$base" "$package"

work=$(mktemp -d "$stage/ascend-package.XXXXXX")
export GIT_INDEX_FILE="$work/index"
git -C "$repo" read-tree "$base"

# Keep only the prior build and test setup changes required by the package diff.
git -C "$repo" diff --binary "$base" "$package^" -- \
    xllm-kernel/setup.py xllm-kernel/test/npu/conftest.py >"$work/build-prerequisites.diff"
git -C "$repo" diff --binary "$package^" "$package" -- \
    xllm-kernel xllm/_npu_runtime.py xllm/core/platform/npu/startup.cpp >"$work/package.diff"
git -C "$repo" apply --cached "$work/build-prerequisites.diff"
git -C "$repo" apply --cached "$work/package.diff"
git -C "$repo" diff --cached --check "$base"
git -C "$repo" write-tree >"$work/package-tree.sha"

git -C "$repo" apply --cached "$patches/acl-preimages.patch"
git -C "$repo" apply --cached "$patches/grouped-int8-measured-acl-with-reuse.patch"
git -C "$repo" diff --cached --check --ignore-space-at-eol "$base"
git -C "$repo" write-tree >"$work/acl-candidate-tree.sha"
printf '%s\n' "$work"
