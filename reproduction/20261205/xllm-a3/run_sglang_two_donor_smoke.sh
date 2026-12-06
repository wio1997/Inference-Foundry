#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
runtime=$(realpath -- "${1:?Staged fusion runtime is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
benchmark_lock=${3:-}
numeric_summary=${4:-}
ablation=${TASK18_SGLANG_DONOR_ABLATION:-}
case "$ablation" in
  '') profile_args=() ;;
  engram-off|fuseep-off|mixed-chunk|prefill-delay)
    [[ -n "$benchmark_lock" ]]
    profile_args=(--profiles 262144)
    ;;
  *) exit 64 ;;
esac
[[ "$runtime" == "$root/sglang-fusion-inputs/two-donor-runtime."* ]]
[[ -s "$runtime/fusion-launch-argv.json" && -s "$runtime/fusion-source-receipt.json" ]]
recipe="$root/foundry-reference-verified/reproduction/20261128/width4-steady"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
if [[ -n "$benchmark_lock" ]]; then
  [[ -s "$numeric_summary" && ! -e "$runtime/baseline/sglang/server.log" ]]
  python3 - "$runtime/fusion-source-receipt.json" "$numeric_summary" <<'PY'
import json, sys
from pathlib import Path
candidate, verified = (Path(name) for name in sys.argv[1:])
summary = json.loads(verified.read_bytes())
assert set(summary['components']) == {'engram', 'fuseep'}
assert all(item['ranks'] == 16 and item['all_equal'] for item in summary['components'].values())
diagnostic = json.loads((verified.parent.parent / 'fusion-source-receipt.json').read_bytes())
runtime = json.loads(candidate.read_bytes())
assert all(diagnostic['patch_sha256'][key] == digest for key, digest in runtime['patch_sha256'].items())
assert {p: row['measured_sha256'] for p, row in diagnostic['source_files'].items()} == {
    p: row['measured_sha256'] for p, row in runtime['source_files'].items()}
PY
fi

deadline=$((SECONDS + 29000))
for key in xllm-smoke-pr2844 xllm-aisbench-pr2844; do
  until [[ -s log/$key.exit ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 30
  done
done

phase=smoke
if [[ -n "$benchmark_lock" ]]; then
  phase=benchmark
fi
if [[ -n "$ablation" ]]; then
  phase="ablation-$ablation"
fi
out=$(mktemp -d -- "$runtime/$phase.XXXXXX")
printf '%s\n' "$out" > "log/active-sglang-two-donor-$phase.txt"
name="task18-sglang-fusion-${out##*.}"
source "$root/acquire_910c_node.sh"
device_wait=${TASK18_SGLANG_DEVICE_WAIT_SECONDS:-2700}
[[ "$device_wait" =~ ^[0-9]+$ ]]
TASK18_MAX_IDLE_HBM_MIB=${TASK18_MAX_IDLE_HBM_MIB:-16384} acquire_910c_node "$pool" "$out/npu-before.txt" "$device_wait"
[[ -z $(ss -Hl 'sport = :18167') ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
python3 - "$runtime/fusion-launch-argv.json" "$out/launch.sh" "$name" "$image" "$ablation" <<'PY'
import json, shlex, sys
from pathlib import Path
source, launch, name, image, ablation = sys.argv[1:]
argv = json.loads(Path(source).read_text())
assert argv[:2] == ['docker', 'run'] and argv[argv.index('--entrypoint')+2] == image
assert 'SGLANG_NPU_ENGRAM_LOOKUP_PREFETCH=1' in argv and 'SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=1' in argv
if ablation:
    # Long-context scheduling trials keep Engram and disable FuseEP reuse.
    flag = ('SGLANG_NPU_ENGRAM_LOOKUP_PREFETCH' if ablation == 'engram-off'
            else 'SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE')
    position, = (i for i, value in enumerate(argv) if value == flag + '=1' and argv[i - 1] == '-e')
    argv[position] = flag + '=0'
    scheduling_flag = {
        'mixed-chunk': '--enable-mixed-chunk',
        'prefill-delay': '--enable-prefill-delayer',
    }.get(ablation)
    if scheduling_flag:
        command = argv[-1]
        assert 'sglang.launch_server ' in command and scheduling_flag not in command
        argv[-1] = f'{command} {scheduling_flag}'
    Path(launch).with_name('donor-ablation.txt').write_text(ablation + '\n')
argv[argv.index('--name')+1] = name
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
if [[ "$ablation" == mixed-chunk || "$ablation" == prefill-delay ]]; then
  curl -fsS --noproxy '*' --max-time 15 http://127.0.0.1:18167/server_info >"$out/$ablation-server-info.json"
  python3 - "$out/$ablation-server-info.json" "$out/$ablation-resolved.json" "$ablation" <<'PY'
from pathlib import Path
import json
import sys

source, receipt = map(Path, sys.argv[1:3])
mode = sys.argv[3]
info = json.loads(source.read_bytes())
keys = ('enable_mixed_chunk', 'chunked_prefill_size', 'speculative_algorithm')
if mode == 'prefill-delay':
    keys += ('enable_prefill_delayer', 'prefill_delayer_max_delay_passes')
resolved = {key: info[key] for key in keys}
if (resolved['enable_mixed_chunk'] is not (mode == 'mixed-chunk')
        or resolved['chunked_prefill_size'] <= 0
        or str(resolved['speculative_algorithm']).upper() != 'DSPARK'):
    raise RuntimeError(f'The DSPark scheduling configuration did not resolve as requested: {resolved}')
if mode == 'prefill-delay' and (resolved['enable_prefill_delayer'] is not True
                                or resolved['prefill_delayer_max_delay_passes'] <= 0):
    raise RuntimeError(f'The prefill delayer did not resolve as requested: {resolved}')
receipt.write_text(json.dumps(resolved, indent=2) + '\n')
PY
fi
python3 "$recipe/check_ready.py" --engine sglang --container "$name" > "$out/ready.json"
python3 "$root/probe_sglang_fusion_prefill.py" "$out/models.json" "$out/prefill-smoke.json"
if [[ -n "$benchmark_lock" ]]; then
  model=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$runtime/assets-state.json")
  python3 "$runtime/run_benchmark.py" --engine sglang --runtime-root "$runtime" --model-path "$model" \
    --server-container "$name" --benchmark-lock "$benchmark_lock" "${profile_args[@]}" --execute > "$out/aisbench.log" 2>&1
fi
