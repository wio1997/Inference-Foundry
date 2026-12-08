#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
previous=$(realpath -e -- "$2")
pool=$(realpath -e -- "$3")
legacy=$(realpath -e -- "$4")
cd -- "$stage"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict inputs.sha256
printf '%s\n' '982ce2e010d63154d7b94f0986aed6310ac9a170a7664bbaf5212608805bfa07  run_sglang_mega_moe.sh' |
    sha256sum --check --strict
python3 -B - <<'PY'
from pathlib import Path

original = Path("run_sglang_mega_moe.sh").read_text()
anchor = 'probe_sglang_mega_moe.py --world "$ranks"'
rendezvous = "torch.distributed.run --standalone --nnodes=1"
assert original.count(anchor) == original.count(rendezvous) == 1
launcher = original.replace(anchor, 'probe_sglang_shared_term.py --world "$ranks"')
launcher = launcher.replace(rendezvous, "torch.distributed.run --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29683")
Path("launch.sh").write_text(launcher)
PY
bash -n launch.sh

printf 'waiting-for-spare-cold32-cross-cycle\n' >queue.phase
pid=$(cat "$previous/queue.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$previous/queue.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$previous/queue.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$previous/queue.exit") == 0 ]] || exit 77
[[ -z $(ss -Htnl 'sport = :29683') ]] || exit 73
printf 'probing-shared-term-on-four-910c-ranks\n' >queue.phase
bash launch.sh "$stage" "$pool" "$legacy" 0 1 ascend
printf 'shared-term-probe-finished\n' >queue.phase
