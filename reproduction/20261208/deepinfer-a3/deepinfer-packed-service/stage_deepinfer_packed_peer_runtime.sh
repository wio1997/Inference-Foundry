#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -- "$1")
peer=$2
keyfile=$(realpath -- "$3")
peer_root=$4
model=$5
cd "$root"
[[ "$peer" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ && "$keyfile" == "$root/log/"* ]]
for path in "$peer_root" "$model"; do [[ "$path" =~ ^/data/[[:alnum:]_./-]+$ ]]; done
exec 9>"$root/log/deepinfer-packed-peer-runtime.lock"
flock -n 9
old="$root/deepinfer-pr285"
host=$(cat "$old/host-runtime-moe-layout-ready.txt")
flash=$(cat "$old/flashmla-runtime-ready.txt")
deps=$(cat "$old/python-deps-ready.txt")
provider=$(cat "$root/log/active-deepinfer-pr285-provider-binding-build.txt")
stage=$(cat "$root/log/active-deepinfer-packed-service.txt")
[[ "$host" == "$old/host-runtime.moe."* && "$provider" == "$old/operator-build."* ]]
[[ "$flash" == "$old/flashmla-runtime."* && "$deps" == "$old/python-deps."* ]]
[[ "$stage" == "$root/log/deepinfer-packed-service."* && "$(cat "$stage/preflight.exit")" == 0 ]]
sha256sum --check --quiet "$provider/operator-archives.sha256" "$host/moe-layout.sha256"
runtime_files=()
while read -r digest filename; do
    [[ "$digest" =~ ^[a-f0-9]{64}$ && "$filename" == "$provider/"* ]]
    runtime_files+=("${filename#"$root"/}")
done <"$provider/operator-archives.sha256"
bundle=$(mktemp -d "$root/log/deepinfer-packed-peer-bundle.XXXXXX")
bundle_rel=${bundle#"$root"/}
stage_rel=${stage#"$root"/}
(cd "$root/datasets-verified" && sha256sum ./*.jsonl >"$bundle/datasets.sha256")
(cd "$stage" && sha256sum --check --quiet packed-overlay.sha256)
ionice -c 3 nice -n 15 tar --exclude='__pycache__' -cf - \
    acquire_910c_node.sh datasets-verified aisbench-tools aisbench-deepinfer-configs log/data-contract.exit \
    "${host#"$root"/}" "${flash#"$root"/}" "${deps#"$root"/}" \
    "${provider#"$root"/}/operator-archives.sha256" "${provider#"$root"/}/vllm_ascend" "${runtime_files[@]}" \
    deepinfer-pr285/host-runtime-moe-layout-ready.txt deepinfer-pr285/flashmla-runtime-ready.txt \
    deepinfer-pr285/python-deps-ready.txt deepinfer-pr285/kv-utilization-verified.txt deepinfer-pr285/benchmark-adapter \
    log/active-deepinfer-pr285-provider-binding-build.txt "$bundle_rel/datasets.sha256" \
    "$stage_rel"/{attention_backend.py,attention_prefill_packed.py,packed-overlay.sha256,probe_deepinfer_head32_quality.py,run_deepinfer_pr285_single.sh,run_xllm_aisbench.py} |
    nice -n 15 zstd -q -1 -T1 >"$bundle/runtime.tar.zst"
read -r digest _ < <(sha256sum "$bundle/runtime.tar.zst")
ssh_peer=(ssh -T -o "UserKnownHostsFile=$keyfile" -o GlobalKnownHostsFile=/dev/null
          -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=8 "root@$peer")
"${ssh_peer[@]}" "cd '$peer_root' && umask 077 && cat >deepinfer-runtime.tar.zst" <"$bundle/runtime.tar.zst"
"${ssh_peer[@]}" "cd '$peer_root' && bash -s -- '$digest' '$stage_rel' '$bundle_rel/datasets.sha256' '$model'" <<'VERIFY'
set -euo pipefail
umask 077
root=$PWD
stage="$root/$2"
datasets="$root/$3"
model=$4
printf '%s  %s\n' "$1" deepinfer-runtime.tar.zst | sha256sum --check --quiet
tar --no-same-owner --no-same-permissions -I zstd -xf deepinfer-runtime.tar.zst
(cd "$root/datasets-verified" && sha256sum --check --quiet "$datasets")
(cd "$stage" && sha256sum --check --quiet packed-overlay.sha256)
python3 - "$model" <<'PY'
from pathlib import Path
import hashlib,json,sys
root=Path.cwd().resolve()
work=root/"deepinfer-pr285"
model=Path(sys.argv[1])
def relocate(value):
    _,sep,rel=value.partition("/deepinfer-pr285/")
    assert sep
    target=(work/rel).resolve(strict=True)
    assert target.is_relative_to(work)
    return target
def pointer(path):
    target=relocate(path.read_text().strip())
    path.write_text(str(target)+"\n")
    return target
host=pointer(work/"host-runtime-moe-layout-ready.txt")
provider=pointer(root/"log/active-deepinfer-pr285-provider-binding-build.txt")
for file in ("flashmla-runtime-ready.txt", "python-deps-ready.txt"):
    pointer(work/file)
for path in (host/"moe-layout.sha256",provider/"operator-archives.sha256"):
    rows=[x.split("  ",1) for x in path.read_text().splitlines()]
    path.write_text("".join(f"{digest}  {relocate(old)}\n" for digest,old in rows))
backend=host/"source/deepinfer/model_executor/layers/attention_backend.py"
assert hashlib.sha256(backend.read_bytes()).hexdigest()=="c004359ce87b873facb6d6c7e90f566c42cbc05668176546ceee5db4b6f4e8dd"
index=model/"quant_model_weights.safetensors.index.json"
assert hashlib.sha256(index.read_bytes()).hexdigest()=="c32977056a3e8bb17d2330d566020f49ff65facb022c25035b8d3fcf5d2af3a2"
names=set(json.loads(index.read_bytes())["weight_map"].values())
assert len(names)==142 and all((model/name).is_file() for name in names)
print("runtime_pointers_checked " + str(len(names)))
PY
sha256sum --check --quiet "$(cat deepinfer-pr285/host-runtime-moe-layout-ready.txt)/moe-layout.sha256" "$(cat log/active-deepinfer-pr285-provider-binding-build.txt)/operator-archives.sha256"
bash -n "$stage/run_deepinfer_pr285_single.sh"
client=sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76
if [[ "$(docker image inspect --format '{{.Id}} {{.Architecture}}' "$client" 2>/dev/null || true)" == "$client arm64" ]]; then
    printf '1\n' >log/aisbench-cached
else
    printf '0\n' >log/aisbench-cached
fi
printf '%s\n' "$1" >log/deepinfer-runtime.sha256
printf '%s\n' "$stage" >log/packed-launcher.path
printf '0\n' >log/deepinfer-runtime-preflight.exit
printf 'deepinfer_runtime_preflight=0\n'
VERIFY
printf '%s\n' "$peer_root" >"$bundle/peer.path"
printf '%s\n' "$digest" >"$bundle/runtime.sha256"
printf '%s\n' "$bundle" >log/staged-deepinfer-packed-peer-runtime.txt
