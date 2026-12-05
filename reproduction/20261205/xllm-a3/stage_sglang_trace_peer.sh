#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
node=${1:?Idle 910C peer required}
peer_root=${2:?Existing peer task directory required}
peer_model=${3:?Peer model directory required}
peer_label=${4:-}
[[ "$node" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]
[[ -z "$peer_label" || "$peer_label" =~ ^[a-z0-9-]+$ ]]
for path in "$peer_root" "$peer_model"; do [[ "$path" =~ ^/data/[[:alnum:]_./-]+$ ]]; done

parent=sglang-diagnostic-inputs
PYTHONPATH="$parent/trace-tools" python3 -B -c 'import brief'
bash -c 'set -e; source "$1"; declare -F task18_910c_node_idle >/dev/null' _ "$root/acquire_910c_node.sh"
runtime=$(cat "$parent/active-runtime.txt")
[[ "$runtime" == "$root/$parent/two-donor-runtime."* && ! -e "$runtime/baseline/sglang/server.log" ]]
relative=${runtime#"$root"/}
ready=foundry-reference-verified/reproduction/20261128/width4-steady/check_ready.py
ready_config="${ready%/*}/deployment/sglang-docker.json"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
bundle_dir=$(mktemp -d -- "$parent/peer-trace-bundle.XXXXXX")
bundle="$bundle_dir/runtime.tar.zst"
python3 - "$runtime/fusion-launch-argv.json" >"$bundle_dir/model.sha256" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

argv = json.loads(Path(sys.argv[1]).read_bytes())
model, = (Path(v.removesuffix(':/model:ro')) for v in argv if v.endswith(':/model:ro'))
for name in ('config.json', 'configuration.json', 'quant_model_weights.safetensors.index.json',
             'tokenizer.json', 'tokenizer_config.json', 'optional/quarot.safetensors'):
    digest = hashlib.sha256()
    with (model / name).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    print(f'{digest.hexdigest()}  {name}')
PY
files=("$relative" "$parent/trace-tools" "$ready" "$ready_config" "$bundle_dir/model.sha256"
       acquire_910c_node.sh run_sglang_mixed_trace.sh run_sglang_mixed_trace_load.py)
ionice -c 3 nice -n 15 tar -cf - --exclude='__pycache__' "${files[@]}" |
  nice -n 15 zstd -q -1 -T1 >"$bundle"
digest=$(sha256sum "$bundle" | cut -d ' ' -f 1)
peer=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=5 "root@$node")
destination=$("${peer[@]}" -n "test \"\$(docker image inspect --format '{{.Id}} {{.Architecture}}' '$image')\" = '$image arm64' && mktemp -d '$peer_root/sglang-peer-trace.XXXXXX'")
[[ "$destination" == "$peer_root/sglang-peer-trace."* && "$destination" =~ ^/data/[[:alnum:]_./-]+$ ]]
"${peer[@]}" "cd '$destination'; umask 077; cat >runtime.tar.zst" <"$bundle"
"${peer[@]}" "cd '$destination' && bash -s -- '$digest' '$relative' '$bundle_dir' '$peer_model'" <<'VERIFY'
set -euo pipefail
umask 077
root=$PWD
digest=$1 relative=$2 bundle_dir=$3 model=$4
printf '%s  %s\n' "$digest" runtime.tar.zst | sha256sum -c -
tar -I zstd -xf runtime.tar.zst --no-same-owner --no-same-permissions
bash -c 'set -e; source "$1"; declare -F task18_910c_node_idle >/dev/null' _ "$root/acquire_910c_node.sh"
cd -- "$model"
sha256sum -c "$root/$bundle_dir/model.sha256"
cd -- "$root"
runtime="$root/$relative"
tools="$root/sglang-diagnostic-inputs/trace-tools"
python3 -B - "$runtime" "$model" <<'PY'
import json
from pathlib import Path
import sys

from run_sglang_mixed_trace_load import frozen_requests

runtime, model = map(Path, sys.argv[1:])
launch = runtime / 'fusion-launch-argv.json'
argv = json.loads(launch.read_bytes())
original, = (v.removesuffix(':/task') for v in argv if v.endswith(':/task'))
model_index, = (i for i, v in enumerate(argv) if v.endswith(':/model:ro'))
argv[model_index] = f'{model}:/model:ro'
argv = [v.replace(original, str(runtime)) for v in argv]
for i, item in enumerate(argv):
    if item == '-v':
        assert Path(argv[i+1].split(':', 1)[0]).exists(), 'A staged host mount is missing'
pending = launch.with_suffix('.next')
pending.write_text(json.dumps(argv) + '\n')
pending.replace(launch)
for length in (131072, 262144):
    rows, digest = frozen_requests(runtime, length)
    print(length, len(rows), digest)
PY
python3 "$tools/sglang_scheduler_trace.py" "$runtime/completion_overlays/scheduler.py" "$tools/scheduler.verified.py" >"$root/trace-patch-verified.json"
cmp -- "$tools/scheduler.py" "$tools/scheduler.verified.py"
bash -n run_sglang_mixed_trace.sh
mkdir -p log
printf '%s\n' "$runtime" >"log/trace-runtime.txt"
printf '%s\n' "$digest" >"log/verified-bundle.sha256"
VERIFY
printf '%s\n' "$destination" >"log/active-sglang-trace-peer-stage${peer_label:+-$peer_label}.txt"
