#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
source_run=$(realpath -- "$3")
overlay=$(realpath -- "$4")
model=$(realpath -- "$5")
pool=$(realpath -- "$6")
legacy=$(realpath -- "$7")
probe=$(realpath -- "$8")
[[ "$stage" == "$root/pr3011-triton-seed."* && "$source_run" == "$root/xllm-a3-pr3011-run."* && "$overlay" == "$root/"* ]]
cd "$stage"
exec {guard}>seeded.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >seeded.exit.next
    mv -- seeded.exit.next seeded.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
package="$root/reference-images/xllm-a3-pr3011"
[[ $(cat "$source_run/engram-eager-gate-overlay.sha256") == "$(sha256sum "$overlay" | cut -d ' ' -f 1)" ]]
engine=$(sha256sum "$package/package/xllm/xllm" | cut -d ' ' -f 1)
read -r measured_engine _ <"$source_run/build.sha256"
if [[ "$measured_engine" != "$engine" ]]; then
    printf 'The measured xLLM engine does not match the staged package\n' >&2
    exit 64
fi
python3 -B - "$source_run/aisbench/measurement_scope.json" "$model/quant_model_weights.safetensors.index.json" "$image" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys

scope = json.loads(Path(sys.argv[1]).read_bytes())
assert scope['engine'] == 'xllm' and scope['runtime_profile'] == 'pr3011'
assert scope['image_id'] == sys.argv[3]
assert scope['model_index_sha256'] == sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
assert scope['host_id'] == sha256(f'TASK-18:{socket.gethostname()}'.encode()).hexdigest()
PY
mkdir runtime
{
    printf '%s  xllm\n' "$engine"
    sha256sum "$package/package-files.sha256" "$overlay" "$root/launch_xllm_pr2844_ranks.sh"
} >runtime/runtime.sha256
initial="$source_run/aisbench/compile_flagged_attempts/warmup_32768_try1/warmup_32768_validated.json"
python3 -B stage_triton_warmup_seed.py seal "$source_run" "$initial" runtime triton-seed >seed-receipt.json.next
mv -- seed-receipt.json.next seed-receipt.json

printf 'waiting-ep16\n' >seeded.phase
probe_pid=$(cat "$probe/probe.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$probe/probe.exit" ]]; do
    kill -0 "$probe_pid"
    ((SECONDS < deadline)) || exit 75
    sleep 15
done

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=7200
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$overlay" TASK18_XLLM_PR3011_TRITON_SEED="$stage"
printf 'starting-cold32\n' >seeded.phase
bash "$root/run-cold32-seeded.sh" "$model" "$pool" "$root/log/cold32-benchmark.lock" 32768
