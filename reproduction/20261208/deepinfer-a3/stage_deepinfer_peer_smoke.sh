#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
recipient=${1:?Idle 910C peer is required}
model=${2:?Peer W8A8 model directory is required}
pool=${3:?Peer pool lock directory is required}
legacy=${4:?Peer legacy lock directory is required}
peer_root=${5:?Approved peer task directory parent is required}
[[ "$recipient" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]
for path in "$model" "$pool" "$legacy" "$peer_root"; do [[ "$path" =~ ^/data/[[:alnum:]_./-]+$ ]]; done

image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
ssh=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o NumberOfPasswordPrompts=0 -o ConnectTimeout=5 "root@$recipient")
destination=$("${ssh[@]}" -n "set -e; umask 077; test \"\$(docker image inspect --format '{{.Id}} {{.Architecture}}' '$image')\" = '$image arm64'; test \"\$(df -B1 --output=avail /data | tail -1)\" -gt \"\$(df -B1 --output=avail /opt | tail -1)\"; mktemp -d '$peer_root/task-18-deepinfer-wv.XXXXXX'")
[[ "$destination" == "$peer_root/task-18-deepinfer-wv."* && "$destination" =~ ^/data/[[:alnum:]_./-]+$ ]]

work="$root/deepinfer-pr285"
host=$(cat "$work/host-runtime-wv-layout-ready.txt")
flash=$(cat "$work/flashmla-runtime-ready.txt")
deps=$(cat "$work/python-deps-ready.txt")
provider=$(cat log/active-deepinfer-pr285-provider-binding-build.txt)
[[ "$host" == "$work/host-runtime.wv."* && "$flash" == "$work/flashmla-runtime."* ]]
[[ "$deps" == "$work/python-deps."* && "$provider" == "$work/operator-build."* ]]
sha256sum -c "$provider/operator-archives.sha256"
sha256sum -c "$host/wv-layout.sha256"
installer=$(find "$provider/csrc/build" -maxdepth 1 -name 'cann-ops-transformer*.run' -type f -print)
[[ -f "$installer" ]]

bundle_dir=$(mktemp -d -- "$work/peer-wv-bundle.XXXXXX")
archive="$bundle_dir/runtime.tar.zst"
ionice -c 3 nice -n 15 tar -C "$root" -cf - \
  run_deepinfer_pr285_single.sh acquire_910c_node.sh \
  deepinfer-pr285/host-runtime-wv-layout-ready.txt deepinfer-pr285/flashmla-runtime-ready.txt \
  deepinfer-pr285/python-deps-ready.txt deepinfer-pr285/benchmark-adapter \
  log/active-deepinfer-pr285-provider-binding-build.txt \
  "${host#"$root"/}" "${flash#"$root"/}" "${deps#"$root"/}" \
  "${provider#"$root"/}/vllm_ascend" "${installer#"$root"/}" \
  "${provider#"$root"/}/provider-abi-registration.json" "${provider#"$root"/}/operator-archives.sha256" |
  nice -n 15 zstd -q -1 -T1 >"$archive"
digest=$(sha256sum "$archive" | cut -d ' ' -f 1)
printf '%s\n' "$destination" >log/active-deepinfer-wv-peer-smoke.txt
"${ssh[@]}" "cd '$destination'; umask 077; cat > runtime.tar.zst" <"$archive"
"${ssh[@]}" "cd '$destination' && bash -s -- '$digest' '$model' '$pool' '$legacy'" <<'VERIFY'
set -euo pipefail
umask 077
digest=$1 model=$2 pool=$3 legacy=$4
printf '%s  %s\n' "$digest" runtime.tar.zst | sha256sum -c
tar -I zstd -xf runtime.tar.zst --no-same-owner --no-same-permissions
test "$(sha256sum "$model/config.json" | cut -d ' ' -f 1)" = 43d3b2bc55626893d59275b32e04068c0fc916f5c382eb91de73bdbade9c88f7
python3 -B - <<'PY'
from pathlib import Path

root = Path.cwd()
work = root / 'deepinfer-pr285'

def relocated(value):
    _, expected, rel = value.partition('/deepinfer-pr285/')
    assert expected
    target = (work / rel).resolve(strict=True)
    assert target.is_relative_to(work)
    return target

def relocate_pointer(path):
    target = relocated(path.read_text().strip())
    path.write_text(str(target) + '\n')
    return target

host = relocate_pointer(work / 'host-runtime-wv-layout-ready.txt')
provider = relocate_pointer(root / 'log/active-deepinfer-pr285-provider-binding-build.txt')
for name in ('flashmla-runtime-ready.txt', 'python-deps-ready.txt'):
    relocate_pointer(work / name)
for receipt in (host / 'wv-layout.sha256', provider / 'operator-archives.sha256'):
    rows = [line.split('  ', 1) for line in receipt.read_text().splitlines()]
    receipt.write_text(''.join(f'{digest}  {relocated(name)}\n' for digest, name in rows))
PY
host=$(cat deepinfer-pr285/host-runtime-wv-layout-ready.txt)
provider=$(cat log/active-deepinfer-pr285-provider-binding-build.txt)
sha256sum -c "$host/wv-layout.sha256"
sha256sum -c "$provider/operator-archives.sha256"
DEEPINFER_910C_CPU_WV_LAYOUT=1 TASK18_LEGACY_NPU_LOCK_DIR="$legacy" \
  nohup bash -c 'timeout --kill-after=45 4800 bash run_deepinfer_pr285_single.sh "$1" "$2" smoke; rc=$?; printf "%s\n" "$rc" >log/peer-smoke.exit; exit "$rc"' _ "$model" "$pool" \
  >log/peer-smoke.log 2>&1 </dev/null &
echo "$!" >log/peer-smoke.pid
printf 'peer smoke started %s\n' "$!"
VERIFY
