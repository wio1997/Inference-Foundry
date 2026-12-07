#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
arm=$1
benchmark_lock=$2
[[ "$arm" == stock || "$arm" == fusion ]]
[[ -d $(dirname -- "$benchmark_lock") ]]
cd -- "$root"
test "$(cat preflight.exit)" = 0
runtime="$root/$arm/runtime"
model=$(cat model.path)
pool=$(cat pool.path)
legacy=$(cat legacy.path)
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
exec {guard}>"$root/standby-arm.lock"
flock -n "$guard"
[[ ! -e "$runtime/baseline/sglang/server.log" && $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
out=$(mktemp -d -- "$runtime/replay.XXXXXX")
name="task18-sglang-standby-$arm-$(basename "$out" | cut -d. -f2)"
printf '%s\n' "$out" >"$root/$arm/active-run.path"
python3 - "$runtime" "$root/$arm/launch-preflight.json" "$name" <<'PY' >"$out/launch.sh"
import hashlib, json, shlex, sys
from pathlib import Path

runtime, receipt = map(Path, sys.argv[1:3])
name = sys.argv[3]
raw = (runtime / "standby-launch-argv.json").read_bytes()
preflight = json.loads(receipt.read_bytes())
assert hashlib.sha256(raw).hexdigest() == preflight["preflight_argv_sha256"]
for relative, expected in preflight.get("native_assets", {}).items():
    assert hashlib.sha256((runtime / relative).read_bytes()).hexdigest() == expected, relative
argv = json.loads(raw)
argv[argv.index("--name") + 1] = name
for index, token in enumerate(argv):
    if token.startswith("task18.run="):
        argv[index] = f"task18.run={name}"
        break
else:
    argv[2:2] = ["--label", f"task18.run={name}"]
if "task=TASK-18" not in argv:
    argv[2:2] = ["--label", "task=TASK-18"]
print(shlex.join(argv))
PY
source "$root/acquire_910c_node.sh"
TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_MAX_IDLE_HBM_MIB=16384 \
    acquire_910c_node "$pool" "$out/npu-before.txt" "${TASK18_SGLANG_DEVICE_WAIT_SECONDS:-2700}"
[[ -z $(ss -Hl 'sport = :18167') ]]
mkdir -p "$runtime/baseline/sglang"
cleanup() {
  observed=$(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true)
  if [[ "$observed" == "$name $image" ]]; then
    docker stop --time 45 "$name" >/dev/null 2>&1 || true
    docker logs "$name" >"$out/docker.log" 2>&1 || true
    docker rm "$name" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM
bash "$out/launch.sh" >"$runtime/baseline/sglang/server.log" 2>&1 &
launch=$!
deadline=$((SECONDS+3600))
until curl --noproxy '*' -fsS --max-time 8 http://127.0.0.1:18167/health >"$out/health.txt" 2>/dev/null; do
    kill -0 "$launch" && ((SECONDS < deadline)) || exit 76
    sleep 15
done
python3 "$root/foundry-reference-verified/reproduction/20261128/width4-steady/check_ready.py" \
    --engine sglang --container "$name" >"$out/ready.json"
python3 "$runtime/run_benchmark.py" --engine sglang --runtime-root "$runtime" --model-path "$model" \
    --server-container "$name" --benchmark-lock "$benchmark_lock" --execute >"$out/aisbench.log" 2>&1
