#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
runtime=$(realpath -- "${1:?Staged fusion runtime is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
[[ "$runtime" == "$root/sglang-fusion-inputs/two-donor-runtime."* ]]
[[ -s "$runtime/fusion-launch-argv.json" && -s "$runtime/fusion-source-receipt.json" ]]
[[ -s "$runtime/continuation_G95_replica_model_fix_20261115/candidate/fusion_numeric_probe.py" ]]
recipe="$root/foundry-reference-verified/reproduction/20261128/width4-steady"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517

deadline=$((SECONDS + 29000))
for key in xllm-smoke-pr2844 xllm-aisbench-pr2844; do
  until [[ -s log/$key.exit ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 30
  done
done

out=$(mktemp -d -- "$runtime/smoke.XXXXXX")
printf '%s\n' "$out" > log/active-sglang-two-donor-smoke.txt
name="task18-sglang-fusion-${out##*.}"
source "$root/acquire_910c_node.sh"
acquire_910c_node "$pool" "$out/npu-before.txt" 2700
[[ -z $(ss -Hl 'sport = :18167') ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
python3 - "$runtime/fusion-launch-argv.json" "$out/launch.sh" "$name" "$image" <<'PY'
import json, shlex, sys
from pathlib import Path
source, launch, name, image = sys.argv[1:]
argv = json.loads(Path(source).read_text())
assert argv[:2] == ['docker', 'run'] and argv[argv.index('--entrypoint')+2] == image
assert 'SGLANG_NPU_ENGRAM_LOOKUP_PREFETCH=1' in argv and 'SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=1' in argv
argv[argv.index('--name')+1] = name
at = argv.index('--entrypoint')
argv[at:at] = ['-e', 'SGLANG_NPU_FUSION_PROBE_DIR=/task/fusion-numeric-checks']
argv[2:2] = ['--label', 'task=TASK-18', '--label', f'task18.run={name}']
Path(launch).write_text(shlex.join(argv) + '\n')
PY

cleanup() {
  owned=$(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true)
  if [[ "$owned" == "$name $image" ]]; then
    docker stop --time 45 "$name" >/dev/null 2>&1 || true
    docker logs "$name" > "$out/docker.log" 2>&1 || true
    docker rm "$name" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM
bash "$out/launch.sh" > "$runtime/baseline/sglang/server.log" 2>&1 &
launch=$!
deadline=$((SECONDS + 3600))
until curl -fsS --noproxy '*' --max-time 5 http://127.0.0.1:18167/v1/models > "$out/models.json.next" 2>/dev/null &&
      curl -fsS --noproxy '*' --max-time 8 http://127.0.0.1:18167/health > "$out/health.txt.next" 2>/dev/null; do
  kill -0 "$launch" && ((SECONDS < deadline)) || exit 76
  sleep 15
done
mv -- "$out/models.json.next" "$out/models.json"
mv -- "$out/health.txt.next" "$out/health.txt"
python3 "$recipe/check_ready.py" --engine sglang --container "$name" > "$out/ready.json"
python3 "$root/probe_sglang_fusion_prefill.py" "$out/models.json" "$out/prefill-smoke.json"
python3 - "$runtime/fusion-numeric-checks" "$out/compared-components.json" <<'PY'
import json, sys
from pathlib import Path
directory, output = map(Path, sys.argv[1:])
results = [json.loads(path.read_bytes()) for path in sorted(directory.glob('*.json'))]
assert {record['component'] for record in results} == {'engram', 'fuseep'}
assert all(record['equal'] is True and 0 <= record['rank'] < 16 for record in results)
output.write_text(json.dumps(results, indent=2) + '\n')
PY
