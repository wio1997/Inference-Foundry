#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
runtime=$(realpath -e -- "$2")
pool=$(realpath -e -- "$3")
legacy=$(realpath -e -- "$4")
cd "$stage"
exec {guard}>geometry.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >geometry.exit.next
    mv -f geometry.exit.next geometry.exit
}
trap finish EXIT
sha256sum --check --strict upload.sha256
[[ $(cat "$runtime/preflight.exit") == 0 ]]
read -r image arch <"$runtime/candidate-image.txt"
[[ "$image" =~ ^sha256:[a-f0-9]{64}$ && "$arch" == arm64 ]]
printf '%s\n' \
    '982ce2e010d63154d7b94f0986aed6310ac9a170a7664bbaf5212608805bfa07  run_sglang_mega_moe.sh' \
    'f03cb24698c8a481c9915cb8fee183dc2ac29fa569136c8cc198f05f388f1e26  probe_xllm_fused_ep.py' \
    '79edc3b5202841616ec7bd7f79f81c632b79b80c9acc60d202a87fad0d11cee0  probe_sglang_mega_moe.py' |
    sha256sum --check --strict
python3 -B - "$image" <<'PY'
from pathlib import Path
import sys

source = Path("run_sglang_mega_moe.sh").read_text()
changes = (
    ("sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517", sys.argv[1]),
    ("source /usr/local/Ascend/cann-9.2.0/set_env.sh", "source /usr/local/Ascend/cann-9.3.0.P256/set_env.sh"),
    ('devices=(--runtime "$driver")', 'devices=(--runtime "$driver" --privileged --tmpfs /usr/local/Ascend/cann-9.2.0:ro)'),
    ("torch.distributed.run --standalone --nnodes=1", "torch.distributed.run --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29689"),
    ('probe_sglang_mega_moe.py --world "$ranks"', 'probe_sglang_cann93_native_geometries.py --world "$ranks"'),
)
for old, new in changes:
    if source.count(old) != 1:
        raise ValueError(f"Missing launcher anchor: {old}")
    source = source.replace(old, new, 1)
Path("launch.sh").write_text(source)
PY
bash -n launch.sh
[[ -z $(ss -Htnl 'sport = :29689') ]]
printf 'validating-native-target-and-draft-geometries\n' >geometry.phase
bash launch.sh "$stage" "$pool" "$legacy" all all runc
printf 'native-target-and-draft-probe-finished\n' >geometry.phase
