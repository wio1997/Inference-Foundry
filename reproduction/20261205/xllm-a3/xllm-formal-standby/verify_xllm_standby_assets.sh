#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
pool=$(realpath -- "$2")
legacy=$(realpath -- "$3")
assets_manifest=$4
shift 4
cd -- "$root"
[[ "$assets_manifest" =~ ^[0-9a-f]{64}$ && $# -gt 0 ]]
exec {guard}>standby-preflight.lock
flock -n "$guard"
printf '%s  %s\n' "$assets_manifest" SHA256SUMS | sha256sum --check --quiet
ionice -c 3 nice -n 15 sha256sum --check --quiet SHA256SUMS
[[ $(cat log/data-contract.exit) == 0 && $(wc -l <log/datasets-verified.tsv) == 8 ]]
[[ $(find datasets-verified -maxdepth 1 -name '*.jsonl' | wc -l) == 8 ]]

if [[ ! -s candidate.path ]]; then
    base=$(cat reusable-candidate.path)
    base_pkg=$(cat reusable-package.path)
    [[ "$base_pkg" == "$base/source/build/lib.linux-aarch64-"* ]]
    trial=$(mktemp -d "$root/log/v41-acl-candidate.standby.XXXXXX")
    mkdir -p "$trial/source/build"
    cp -al -- "$base/source/.git" "$trial/source/.git"
    pkg="$trial/source/build/${base_pkg##*/}"
    ionice -c 3 nice -n 15 python3 stage_xllm_standby_package.py build primary-package.json reusable.json "$base_pkg" package-delta "$pkg" >package-fit.json
    printf '%s\n' "$pkg" >"$trial/package-ready.txt"
    cp -- engine.sha256 "$trial/"
    printf '%s\n' "$root/engram/engram_hash_state.bin" >"$trial/trial-engram-state.path"
    printf '%s\n' "$trial" >candidate.path
fi
trial=$(cat candidate.path)
pkg=$(cat "$trial/package-ready.txt")
[[ "$trial" == "$root/log/v41-acl-candidate.standby."* && "$pkg" == "$trial/source/build/lib.linux-aarch64-"* ]]
[[ $(git -C "$trial/source" rev-parse HEAD) == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
printf '%s  %s\n' "$(cat engine.sha256)" "$pkg/xllm/xllm" | sha256sum --check --quiet
printf '%s  %s\n' 1dca0dc37ab7c2a215e828367cc369fa41dd8bedd82db75191e6108f946fbf3b "$pkg/xllm/python/attention/csa2_attention.py" | sha256sum --check --quiet
for script in acquire_910c_node.sh run_xllm_cann93_bench.sh launch_xllm_pr2844_ranks.sh; do
    bash -n "$script"
done

runtime=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
client=sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76
for image in "$runtime" "$client"; do
    [[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
done
python3 - "$@" <<'PY'
from pathlib import Path
import hashlib
import json
import subprocess
import sys

root = Path.cwd()
controls = json.loads((root / "model-controls.json").read_text())
located = subprocess.check_output(
    ["find", *sys.argv[1:], "-maxdepth", "5", "-type", "d", "-name", "DeepSeek-V4.1-Flash-1017-w8a8", "-print"],
    text=True,
)
for name in sorted(set(located.splitlines())):
    path = Path(name)
    if not all((path / key).is_file() and hashlib.sha256((path / key).read_bytes()).hexdigest() == expected
               for key, expected in controls["hashes"].items()):
        continue
    if not all((path / shard).is_file() for shard in controls["shard_names"]):
        continue
    (root / "model.path").write_text(str(path.resolve()) + "\n")
    print("STANDBY_MODEL_CONTROLS", len(controls["hashes"]), len(controls["shard_names"]))
    break
else:
    raise ValueError("No matching local 1017 W8A8 checkpoint")
PY
for device in {0..15}; do [[ -f "$pool/$device" && -f "$legacy/device-$device.lock" ]]; done
printf '%s\n' "$pool" >pool.path
printf '%s\n' "$legacy" >legacy.path

timeout --kill-after=5 90 docker run --rm --runtime runc --network none --security-opt seccomp=unconfined --cpus 2 --memory 6g -e ASCEND_VISIBLE_DEVICES=void -v "$root:$root:ro" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro --entrypoint /bin/bash "$runtime" -lc '
    source /usr/local/Ascend/cann/set_env.sh
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec bash /opt/xllm/docker/entrypoint.sh "$1/xllm/xllm" --help
' -- "$pkg" >runtime-help.log 2>&1
grep -Eqi 'flags|usage' runtime-help.log
printf '0\n' >"$trial/build.exit"
printf '0\n' >standby-preflight.exit
cat package-fit.json
