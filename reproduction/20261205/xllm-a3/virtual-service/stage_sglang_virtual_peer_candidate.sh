#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
peer=$2
keyfile=$(realpath -- "$3")
model=$4
workspace=$5
pool_dir=$6
legacy_dir=$7
cd "$root"
[[ "$peer" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]
for path in "$model" "$workspace" "$pool_dir" "$legacy_dir"; do
    [[ "$path" =~ ^/[[:alnum:]_./-]+$ ]]
done
[[ "$keyfile" == "$root/log/"* ]]
exec 9>"$root/log/sglang-virtual-peer-stage.lock"
flock -n 9
stage=$(cat "$root/log/active-sglang-qli-virtual-service.txt")
runtime=$(cat "$stage/runtime.path")
[[ "$stage" == "$root/log/sglang-qli-geometry.virtual-service."* ]]
[[ "$runtime" == "$root/sglang-diagnostic-inputs/two-donor-runtime."* && -s "$stage/verified-launch.path" ]]
work=$(mktemp -d "$root/log/sglang-virtual-peer-relay.XXXXXX")
peer_ssh=(ssh -T -o "UserKnownHostsFile=$keyfile" -o GlobalKnownHostsFile=/dev/null
          -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=8 "root@$peer")
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
peer_root=$("${peer_ssh[@]}" -n "set -e; umask 077; test \"\$(docker image inspect --format '{{.Id}} {{.Architecture}}' '$image')\" = '$image arm64'; test -s '$model/config.json'; command -v zstd >/dev/null; mkdir -p '$workspace'; mktemp -d '$workspace/task-18-sglang-virtual-peer.XXXXXX'")
[[ "$peer_root" == "$workspace"/task-18-sglang-virtual-peer.* && "$peer_root" =~ ^/[[:alnum:]_./-]+$ ]]
ready=foundry-reference-verified/reproduction/20261128/width4-steady/check_ready.py
relative_runtime=${runtime#"$root"/}
relative_stage=${stage#"$root"/}
files=("$relative_runtime" sglang-diagnostic-inputs/trace-tools "$ready" "${ready%/*}/deployment/sglang-docker.json"
       acquire_910c_node.sh)
for f in "$relative_stage"/{qli_local_preparation.py,qli_query_parallel.py,qli_virtual_pages.py,sglang_qli_restore_virtual_indices.py,run_sglang_mixed_trace.sh,run_sglang_mixed_trace_load.py}; do
    files+=("$f")
done
python3 - "$runtime/fusion-launch-argv.json" >"$work/model.sha256" <<'PY'
import hashlib,json,sys
from pathlib import Path
rows=json.loads(Path(sys.argv[1]).read_bytes())
model,=(Path(a.removesuffix(":/model:ro")) for a in rows if a.endswith(":/model:ro"))
for name in ("config.json","configuration.json","quant_model_description.json",
             "quant_model_weights.safetensors.index.json","tokenizer.json","tokenizer_config.json","optional/quarot.safetensors"):
    path=model/name
    if not path.is_file() and name=="configuration.json":
        continue
    with path.open("rb") as f:
        digest=hashlib.sha256()
        for chunk in iter(lambda:f.read(8<<20),b""):
            digest.update(chunk)
    print(digest.hexdigest()+"  "+name)
PY
files+=("${work#"$root"/}/model.sha256")
ionice -c 3 nice -n 15 tar --exclude='mixed-trace.*' --exclude='__pycache__' -cf - "${files[@]}" |
    nice -n 15 zstd -q -1 -T1 >"$work/runtime.tar.zst"
read -r digest _ < <(sha256sum "$work/runtime.tar.zst")
"${peer_ssh[@]}" "cd '$peer_root' && umask 077 && cat >runtime.tar.zst" <"$work/runtime.tar.zst"
"${peer_ssh[@]}" "cd '$peer_root' && bash -s -- '$digest' '$relative_runtime' '$relative_stage' '${work#"$root"/}/model.sha256' '$model' '$pool_dir' '$legacy_dir'" <<'VERIFY'
set -euo pipefail
umask 077
root=$PWD
digest=$1
runtime="$root/$2"
stage="$root/$3"
models="$root/$4"
model=$5
pool=$6
legacy=$7
printf '%s  %s\n' "$digest" runtime.tar.zst | sha256sum --check --quiet
tar --no-same-owner --no-same-permissions -I zstd -xf runtime.tar.zst
(cd "$model" && sha256sum --check --quiet "$models")
python3 - "$runtime" "$stage" "$model" <<'PY'
from pathlib import Path
import hashlib,json,sys
runtime,stage,model=map(Path,sys.argv[1:])
launch=runtime/"fusion-launch-argv.json"
argv=json.loads(launch.read_text())
original,=(v.removesuffix(":/task") for v in argv if v.endswith(":/task"))
model_index,=(i for i,v in enumerate(argv) if v.endswith(":/model:ro"))
argv[model_index]=str(model)+":/model:ro"
argv=[v.replace(original,str(runtime)) for v in argv]
for i,v in enumerate(argv):
    if v=="-v":
        assert Path(argv[i+1].split(":",1)[0]).exists(), "A staged host mount is missing"
pending=launch.with_suffix(".next")
pending.write_text(json.dumps(argv,indent=2)+"\n")
pending.replace(launch)
index=json.loads((model/"quant_model_weights.safetensors.index.json").read_text())
shards=set(index["weight_map"].values())
assert len(shards)==142 and all((model/f).is_file() for f in shards)
sys.path.insert(0,str(stage))
from run_sglang_mixed_trace_load import frozen_requests
for length in (131072,262144):
    rows,digest=frozen_requests(runtime,length)
    assert len(rows)==32
    print("frozen_input",length,digest)
PY
test -d "$pool"
test -d "$legacy"
mkdir -p log
export TASK18_SGLANG_TRACE_ROOT="$root"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_SGLANG_QLI_VIRTUAL_OVERLAY="$stage"
TASK18_SGLANG_TRACE_DRY_RUN=1 bash "$stage/run_sglang_mixed_trace.sh" "$runtime" "$pool" "$root/sglang-diagnostic-inputs/trace-tools" 262144 isolated
out=$(cat "$stage/artifact.path")
test -s "$out/qli-virtual-overlay.json" && test ! -f "$out/container.id"
cp "$stage/artifact.path" "$stage/verified-launch.path"
printf '%s\n' "$digest" >log/verified-bundle.sha256
printf '0\n' >"$stage/peer-preflight.exit"
printf 'peer_launch_ready=%s\n' "${out##*/}"
VERIFY
printf '%s\n' "$peer_root" >"$work/peer.path"
printf '%s\n' "$digest" >"$work/verified-bundle.sha256"
printf '%s\n' "$work" >log/staged-sglang-virtual-peer.txt.next
mv -f log/staged-sglang-virtual-peer.txt.next log/staged-sglang-virtual-peer.txt
printf '%s\n' "$peer_root"
