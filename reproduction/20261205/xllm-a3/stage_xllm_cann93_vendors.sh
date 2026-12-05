#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
original="$root/xllm-dsv41-pr2844/source"
candidate=$(cat reference-images/xllm-official-a3-cann9.3/source-staged.txt)
[[ "$candidate" == "$root/xllm-a3-cann93-source."* && -s "$candidate/model-source.sha256" ]]
[[ -s "$root/catlass-optional-sources.patch" ]]
export GIT_NO_LAZY_FETCH=1

materialize_vendors() {
  local cached=$1 checkout=$2 prefix=$3 entry meta path mode pin cached_module target_module full_path
  while IFS= read -r -d '' entry; do
    meta=${entry%%$'\t'*}
    path=${entry#*$'\t'}
    read -r mode _ pin <<< "$meta"
    [[ "$mode" == 160000 ]] || continue
    cached_module="$cached/$path"
    target_module="$checkout/$path"
    full_path="$prefix$path"
    if [[ ! -e "$cached_module/.git" ]]; then
      if [[ "$full_path" != */catlass/* ]]; then
        printf 'Missing pinned vendor %s at %s\n' "$full_path" "$pin" >&2
        return 65
      fi
      printf 'optional CATLASS source omitted %s %s\n' "$full_path" "$pin"
      continue
    fi
    git -C "$cached_module" cat-file -e "$pin^{commit}"
    if [[ -e "$target_module/.git" ]]; then
      [[ $(git -C "$target_module" rev-parse HEAD) == "$pin" ]]
    else
      git clone --quiet --shared --no-checkout -- "$cached_module" "$target_module"
      git -C "$target_module" checkout --quiet --detach "$pin"
    fi
    git -C "$target_module" config --local submodule.active .
    printf '%s %s\n' "$pin" "$full_path"
    materialize_vendors "$cached_module" "$target_module" "$full_path/"
  done < <(git -C "$checkout" ls-tree -r -z HEAD)
}

materialize_vendors "$original" "$candidate" '' > "$candidate/verified-vendor-revisions.txt"
git -C "$candidate" submodule status --recursive > "$candidate/verified-submodule-status.txt"
awk '$1 ~ /^[-+U]/ && $2 !~ /(^|\/)catlass\// { print > "/dev/stderr"; failed=1 } END { exit failed }' \
  "$candidate/verified-submodule-status.txt"
if ! git -C "$candidate" apply --reverse --check "$root/catlass-optional-sources.patch" 2>/dev/null; then
  git -C "$candidate" apply --check "$root/catlass-optional-sources.patch"
  git -C "$candidate" apply "$root/catlass-optional-sources.patch"
fi
git -C "$candidate" diff --check
sha256sum -c "$candidate/model-source.sha256"
date -Iseconds > "$candidate/vendor-ready.txt"
