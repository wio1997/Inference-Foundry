#!/usr/bin/env bash
set -euo pipefail

driver=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -- "${TASK18_VLLM_SPEC4_ROOT:?Task root required}")
cd -- "$root"
model=$(realpath -- "${1:?Pinned checkpoint directory is required}")
device_locks=$(realpath -- "${2:?The shared device lock directory is required}")
benchmark_lock=${3:?The existing reference benchmark lock is required}
profiles=()
if [[ -n "${TASK18_VLLM_SPEC4_PROFILES:-}" ]]; then
  read -r -a lengths <<<"$TASK18_VLLM_SPEC4_PROFILES"
  ((${#lengths[@]} > 0))
  for length in "${lengths[@]}"; do
    [[ "$length" =~ ^(32768|65536|131072|262144)$ ]]
  done
  profiles=(--profiles "${lengths[@]}")
fi
recipe="$root/foundry-reference-verified/reproduction/20261128/width4-steady"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c

deadline=$((SECONDS + 31500))
image_ready() {
  if [[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image" 2>/dev/null || true) == "$image arm64" ]]; then
    return 0
  fi
  local marker
  for marker in log/vllm-reference-oci-stage.exit log/vllm-peer-import.exit; do
    if [[ -s "$marker" && $(cat "$marker") == 0 ]]; then
      return 0
    fi
  done
  return 1
}
until image_ready; do
  ((SECONDS < deadline)) || exit 75
  sleep 30
done
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]

run_reference_python() {
  python3 - "$@" <<'PY'
import hashlib
import runpy
import sys
from pathlib import Path

# The host has Python 3.9. The pinned recipe uses Python 3.11's file hashing API.
if not hasattr(hashlib, 'file_digest'):
    def file_digest(stream, algorithm):
        digest = hashlib.new(algorithm)
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        return digest

    hashlib.file_digest = file_digest

script = Path(sys.argv[1]).resolve()
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name='__main__')
PY
}

mapfile -t prepared < <(find foundry-runs -maxdepth 2 -type f -name prepared.json -print)
[[ ${#prepared[@]} == 1 ]]
runtime=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["runtimes"]["vllm"])' "${prepared[0]}")
[[ "$runtime" == "$root/foundry-runs/"* && -f "$runtime/run_benchmark.py" ]]

out=$(mktemp -d -- "$root/foundry-runs/vllm-four-proposal-receipt.XXXXXX")
printf '%s\n' "$out" > "$driver/actual-reference.path"
name=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate_container_name"])' "$driver/preflight.json")
source "$root/acquire_910c_node.sh"
acquire_910c_node "$device_locks" "$out/npu-before.txt" 2700
[[ -z $(ss -Hl 'sport = :18168') && -z $(ss -Hl 'sport = :18288') ]]

cp -- "$driver/launch-four-proposals.sh" "$out/launch.sh"
[[ $(head -c 11 "$out/launch.sh") == 'docker run ' ]]

observation_log="$runtime/baseline/vllm/server.log"
mkdir -p -- "${observation_log%/*}"
if [[ -e "$observation_log" || -L "$observation_log" ]]; then
  mv -T -- "$observation_log" "$out/prior-observation.log"
fi
ln -s -- "$out/server.log" "$observation_log"

cleanup() {
  status=$(docker inspect --format '{{index .Config.Labels "archive.branch"}} {{.Image}}' "$name" 2>/dev/null || true)
  if [[ "$status" == "sglang-dsv4.1flash1017-910c $image" ]]; then
    docker stop --time 45 "$name" >/dev/null 2>&1 || true
    docker logs "$name" > "$out/docker.log" 2>&1 || true
    docker rm "$name" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM
bash "$out/launch.sh" > "$out/server.log" 2>&1 &
launch=$!

deadline=$((SECONDS + 4000))
until curl -fsS --noproxy '*' --max-time 5 http://127.0.0.1:18168/v1/models > "$out/models.json.next" 2>/dev/null &&
      curl -fsS --noproxy '*' --max-time 5 http://127.0.0.1:18168/health > "$out/health.txt.next" 2>/dev/null; do
  kill -0 "$launch" && ((SECONDS < deadline)) || exit 76
  sleep 15
done
mv -- "$out/models.json.next" "$out/models.json"
mv -- "$out/health.txt.next" "$out/health.txt"
python3 "$driver/check_ready.py" --engine vllm --container "$name" > "$out/generation.json"
[[ "$observation_log" -ef "$out/server.log" && -s "$observation_log" ]]
python3 "$runtime/run_benchmark.py" --engine vllm --runtime-root "$runtime" --model-path "$model" \
  --server-container "$name" --benchmark-lock "$benchmark_lock" "${profiles[@]}" --execute > "$out/aisbench.log" 2>&1
