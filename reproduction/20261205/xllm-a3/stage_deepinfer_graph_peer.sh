#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
source_host=${1:?Source 910C is required}
target_host=${2:?Target 910C is required}
peer_root=${3:?Existing DeepInfer staging directory is required}
trace_root=${4:?Target SGLang diagnostic directory is required}
model=${5:?Fixed target checkpoint directory is required}
pool=${6:?Target pool lock directory is required}
legacy=${7:?Target legacy lock directory is required}
secondary=${8:?Target secondary legacy lock directory is required}
for host in "$source_host" "$target_host"; do [[ "$host" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; done
for dir in "$peer_root" "$trace_root" "$model" "$pool" "$legacy" "$secondary"; do [[ "$dir" =~ ^/data/[[:alnum:]_./-]+$ ]]; done
[[ "$source_host" != "$target_host" ]]
from=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=5 "root@$source_host")
to=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=5 "root@$target_host")
bundle=$(mktemp -d deepinfer-peer-graph-headroom.XXXXXX)
archive="$bundle/runtime.tar.zst"

"${from[@]}" "cd '$peer_root' && bash -s" >"$archive" <<'EXPORT'
set -euo pipefail
work="$PWD/deepinfer-pr285"
runtime=$(cat "$work/host-runtime-moe-layout-ready.txt")
flash=$(cat "$work/flashmla-runtime-ready.txt")
deps=$(cat "$work/python-deps-ready.txt")
provider=$(cat log/active-deepinfer-pr285-provider-binding-build.txt)
[[ "$runtime" == "$work/host-runtime.moe."* && "$flash" == "$work/flashmla-runtime."* ]]
[[ "$deps" == "$work/python-deps."* && "$provider" == "$work/operator-build."* ]]
sha256sum -c "$provider/operator-archives.sha256" >&2
[[ $(sha256sum "$runtime/source/deepinfer/model_executor/models/v4_modules/mlp.py" | cut -d ' ' -f 1) == d86e652287e6abe47ac5ade4d91ac40856e7b03a7fb1eeecf046b149fb9753a6 ]]
ionice -c 3 nice -n 15 tar -cf - --exclude=__pycache__ --exclude='gloo-smoke.*' -- \
  "${runtime#"$PWD"/}" "${flash#"$PWD"/}" "${deps#"$PWD"/}" "${provider#"$PWD"/}" \
  deepinfer-pr285/benchmark-adapter deepinfer-pr285/host-runtime-moe-layout-ready.txt \
  deepinfer-pr285/flashmla-runtime-ready.txt deepinfer-pr285/python-deps-ready.txt \
  log/active-deepinfer-pr285-provider-binding-build.txt | nice -n 15 zstd -q -1 -T1
EXPORT
digest=$(sha256sum "$archive" | cut -d ' ' -f 1)
"${to[@]}" -n "umask 077; test -d '$trace_root'; mkdir -m 0700 '$peer_root'"
"${to[@]}" "cd '$peer_root' && umask 077 && cat >runtime.tar.zst.next" <"$archive"
tar -cf - run_deepinfer_pr285_single.sh acquire_910c_node.sh | "${to[@]}" "cd '$peer_root' && umask 077 && tar -xf -"
"${to[@]}" "cd '$peer_root' && bash -s -- '$digest' '$trace_root' '$model' '$pool' '$legacy' '$secondary'" <<'VERIFY'
set -euo pipefail
umask 077
digest=$1 trace_root=$2 model=$3 pool=$4 legacy=$5 secondary=$6
printf '%s  %s\n' "$digest" runtime.tar.zst.next | sha256sum -c -
mv -- runtime.tar.zst.next runtime.tar.zst
tar -I zstd -xf runtime.tar.zst --no-same-owner --no-same-permissions
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
[[ $(sha256sum "$model/config.json" | cut -d ' ' -f 1) == 43d3b2bc55626893d59275b32e04068c0fc916f5c382eb91de73bdbade9c88f7 ]]
provider=$(cat log/active-deepinfer-pr285-provider-binding-build.txt)
sha256sum -c "$provider/operator-archives.sha256"
printf '%s\n' "$digest" >log/graph-headroom-runtime.sha256
TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_SECONDARY_LEGACY_NPU_LOCK_DIR="$secondary" \
DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964 \
  nohup bash -c '
    finish() { rc=$?; printf "%s\n" "$rc" >log/graph-headroom-smoke.exit; }
    trap finish EXIT
    trap "exit 143" TERM
    deadline=$((SECONDS+8000))
    until [[ -s "$1/log/single-trace-following-mode.exit" ]]; do
      ((SECONDS < deadline)) || exit 75
      sleep 20
    done
    timeout --kill-after=45 6000 bash run_deepinfer_pr285_single.sh "$2" "$3" smoke
  ' _ "$trace_root" "$model" "$pool" >log/graph-headroom-smoke.log 2>&1 </dev/null &
printf '%s\n' "$!" >log/graph-headroom-smoke.pid
printf 'DeepInfer headroom smoke queued as PID %s\n' "$!"
VERIFY
