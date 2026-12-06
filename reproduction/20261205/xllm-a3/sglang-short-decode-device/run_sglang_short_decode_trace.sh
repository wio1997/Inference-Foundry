#!/usr/bin/env bash
set -euo pipefail

local_tools=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -- "${TASK18_SGLANG_TRACE_ROOT:?Absolute TASK-18 run root is required}")
[[ "$local_tools" == "$root/log/sglang-qli-geometry."* ]]
cd -- "$root"
runtime=$(realpath -- "${1:?Fresh diagnostic-only fusion runtime is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
tools=$(realpath -- "${3:?Staged request-trace support directory is required}")
input_tokens=${4:-262144}
mode=${5:-after-formal}
profile_step=${TASK18_SGLANG_PREFILL_PROFILE_STEP:-}
short_decode_profile=${TASK18_SGLANG_SHORT_DECODE_PROFILE:-0}
[[ "$short_decode_profile" == 0 || "$short_decode_profile" == 1 ]]
dp_coordination=${TASK18_SGLANG_DP_SPEC_PREFILL_COORDINATION:-}
dp_engram_overlay=${TASK18_SGLANG_DP_ENGRAM_OVERLAY:-}
dp_sparse_overlay=${TASK18_SGLANG_DP_SPARSE_OVERLAY:-}
qli_work_overlay=${TASK18_SGLANG_QLI_WORK_OVERLAY:-}
device_wait=${TASK18_SGLANG_TRACE_DEVICE_WAIT_SECONDS:-2700}
virtual_overlay=${TASK18_SGLANG_QLI_VIRTUAL_OVERLAY:-}
dry_run=${TASK18_SGLANG_TRACE_DRY_RUN:-0}
[[ "$dry_run" == 0 || "$dry_run" == 1 ]]
if [[ -n "$virtual_overlay" ]]; then
  [[ "$mode" == isolated && "$input_tokens" == 262144 && -z "$qli_work_overlay" && -z "$profile_step" ]]
  virtual_overlay=$(realpath -- "$virtual_overlay")
  [[ "$virtual_overlay" == "$local_tools" ]]
fi
[[ "$input_tokens" == 32768 || "$input_tokens" == 65536 || "$input_tokens" == 131072 || "$input_tokens" == 262144 ]]
[[ "$mode" == after-formal || "$mode" == isolated ]]
[[ -z "$dp_coordination" || "$dp_coordination" == 0 || "$dp_coordination" == 1 ]]
[[ -z "$dp_engram_overlay" || ( "$dp_coordination" == 1 && -s "$dp_engram_overlay" ) ]]
[[ -z "$dp_sparse_overlay" || ( "$dp_coordination" == 1 && -s "$dp_sparse_overlay" ) ]]
[[ -z "$qli_work_overlay" || ( "$mode" == isolated && "$input_tokens" == 262144 && -z "$profile_step" && -s "$qli_work_overlay" && -s "$tools/sglang_qli_candidate_work.py" ) ]]
parent="$root/sglang-diagnostic-inputs"
[[ "$runtime" == "$parent/two-donor-runtime."* ]]
if [[ "$tools" == "$parent/short-decode-device-tools."* ]]; then
  [[ "$mode" == isolated && "$input_tokens" == 32768 && "$short_decode_profile" == 1 && -z "$profile_step" ]]
  [[ -z "$virtual_overlay" && -z "$qli_work_overlay" && -s "$tools/profiled-collector.json" ]]
elif [[ "$tools" == "$parent/prefill-device-tools."* ]]; then
  [[ "$mode" == isolated && "$input_tokens" == 262144 && ( "$profile_step" == 1 || "$profile_step" == 32 ) ]]
  [[ -s "$tools/profiled-collector.json" ]]
else
  [[ "$tools" == "$parent/trace-tools" || "$tools" == "$parent/following-batch-tools."* ]]
  [[ -z "$profile_step" && "$short_decode_profile" == 0 ]]
fi
[[ -s "$runtime/fusion-launch-argv.json" ]]
[[ -s "$tools/scheduler.py" && -s "$tools/probe.py" && -s "$tools/sglang_scheduler_trace.py" ]]
PYTHONPATH="$tools" python3 -B -c 'import brief'
ready="$root/foundry-reference-verified/reproduction/20261128/width4-steady/check_ready.py"
[[ -s "$ready" && -s "${ready%/*}/deployment/sglang-docker.json" ]]

if [[ "$mode" == after-formal ]]; then
  deadline=$((SECONDS + 144000))
  for phase in sglang-two-donor-formal-wv-layout-retry xllm-cann93-bench; do
    until [[ -s "log/$phase.exit" ]]; do
      ((SECONDS < deadline)) || exit 75
      sleep 45
    done
  done
  [[ $(cat log/sglang-two-donor-formal-wv-layout-retry.exit) == 0 ]]
else
  [[ -n "${TASK18_LEGACY_NPU_LOCK_DIR:-}" ]]
fi

image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
out=$(mktemp -d -- "$runtime/mixed-trace.XXXXXX")
mkdir "$out/events"
if [[ "$dry_run" == 0 ]]; then
  printf '%s\n' "$out" >log/active-sglang-mixed-trace.txt
fi
printf '%s\n' "$out" >"$local_tools/artifact.path.next"
mv -f "$local_tools/artifact.path.next" "$local_tools/artifact.path"
rid="task18-mixed-${out##*.}"
name="task18-sglang-trace-${out##*.}"
if [[ "$dry_run" == 0 ]]; then
  source "$root/acquire_910c_node.sh"
  TASK18_MAX_IDLE_HBM_MIB=${TASK18_MAX_IDLE_HBM_MIB:-16384} acquire_910c_node "$pool" "$out/npu-before.txt" "$device_wait"
  [[ -z $(ss -Hl 'sport = :18167') ]]
fi

python3 - "$runtime" "$tools" "$out" "$name" "$rid" "$image" "$profile_step" "$dp_coordination" "$dp_engram_overlay" "$dp_sparse_overlay" "$qli_work_overlay" "$virtual_overlay" "$short_decode_profile" <<'PY'
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import sys

runtime, tools, out = map(Path, sys.argv[1:4])
name, rid, image, profile_step, dp_coordination, dp_engram_overlay, dp_sparse_overlay, qli_work_overlay, virtual_overlay, short_decode_profile = sys.argv[4:]
required = '1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990'
assert hashlib.sha256((runtime / 'completion_overlays/scheduler.py').read_bytes()).hexdigest() == required
argv = json.loads((runtime / 'fusion-launch-argv.json').read_bytes())
entry = argv.index('--entrypoint')
assert argv[:2] == ['docker', 'run'] and argv[entry + 2] == image
source = str(runtime / 'completion_overlays/scheduler.py')
indices = [i for i, part in enumerate(argv) if part.startswith(source + ':') and argv[i - 1] == '-v']
assert len(indices) == 1
i = indices[0]
argv[i] = str(tools / 'scheduler.py') + ':' + argv[i].split(':', 1)[1]
paths = [i for i, part in enumerate(argv) if part.startswith('PYTHONPATH=') and argv[i - 1] == '-e']
assert len(paths) == 1
i = paths[0]
argv[i] = 'PYTHONPATH=/request-trace:' + argv[i].split('=', 1)[1]
audit = 'SGLANG_G95_MAPPING_AUDIT_PLAN='
mapping, = (i for i, part in enumerate(argv) if part.startswith(audit) and argv[i - 1] == '-e')
original_plan = Path(argv[mapping].split('=', 1)[1]).relative_to('/task')
plan = json.loads((runtime / original_plan).read_bytes())
plan['output_dir'] = '/request-trace-events/mapping-audit'
(out / 'events' / 'mapping-audit-plan.json').write_text(json.dumps(plan) + '\n')
argv[mapping] = audit + '/request-trace-events/mapping-audit-plan.json'
audit_outputs = {
    'SGLANG_G95_ROUTE_CAPTURE_DIR': 'route-histograms',
    'SGLANG_BALANCED_REFILL_AUDIT': 'refill-route.jsonl',
    'SGLANG_COMPLETION_SNAPSHOT_AUDIT': 'completion-publication.jsonl',
}
for key, filename in audit_outputs.items():
    index, = (i for i, part in enumerate(argv) if part.startswith(key + '=') and argv[i - 1] == '-e')
    argv[index] = f'{key}=/request-trace-events/{filename}'
shadow_key = 'SGLANG_G48_VALIDATE_DIR='
shadow = [i for i, part in enumerate(argv)
          if part.startswith(shadow_key) and part != shadow_key and argv[i - 1] == '-e']
if shadow:
    index, = shadow
    previous = runtime / Path(argv[index].removeprefix(shadow_key)).relative_to('/task')
    output = out / 'events/g48-smla'
    output.mkdir()
    if (previous / 'ARMED').is_file():
        shutil.copyfile(previous / 'ARMED', output / 'ARMED')
    argv[index] = shadow_key + '/request-trace-events/g48-smla'
argv[argv.index('--name') + 1] = name
argv[entry:entry] = ['-v', f'{tools}:/request-trace:ro', '-v', f'{out / "events"}:/request-trace-events',
                     '-e', f'SGLANG_REQUEST_TRACE_RID={rid}', '-e', 'SGLANG_REQUEST_TRACE_DIR=/request-trace-events']
if (runtime / 'sglang_penalty133').is_dir():
    # The G112 vendor check writes once per rank to a fixed container path.
    vendor_hits = out / 'events/g112-vendor-hits'
    vendor_hits.mkdir()
    argv[entry:entry] = ['-v', f'{vendor_hits}:/task/sglang_penalty133/vendor_hits']
if profile_step:
    argv[entry:entry] = ['-e', f'SGLANG_PREFILL_PROFILE_STEP={profile_step}']
    (out / 'requested-prefill-profile-step.txt').write_text(profile_step + '\n')
if short_decode_profile == "1":
    argv[entry:entry] = ['-e', 'SGLANG_SHORT_DECODE_PROFILE=1']
    (out / 'requested-short-decode-profile.txt').write_text('pure C4 Decode replay\n')
if dp_coordination:
    key = 'SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION='
    existing = [i for i, part in enumerate(argv) if part.startswith(key) and argv[i - 1] == '-e']
    if existing:
        index, = existing
        argv[index] = key + dp_coordination
    else:
        argv[entry:entry] = ['-e', key + dp_coordination]
    (out / 'dp-spec-prefill-coordination.txt').write_text(dp_coordination + '\n')
if dp_engram_overlay:
    destination = ':/sgl-workspace/sglang/python/sglang/srt/layers/engram.py:ro'
    index, = (i for i, part in enumerate(argv) if part.endswith(destination) and argv[i - 1] == '-v')
    overlay = Path(dp_engram_overlay).resolve(strict=True)
    argv[index] = str(overlay) + destination
    (out / 'dp-engram-overlay.sha256').write_text(hashlib.sha256(overlay.read_bytes()).hexdigest() + '\n')
if dp_sparse_overlay:
    destination = ':/sgl-workspace/sglang/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:ro'
    overlay = Path(dp_sparse_overlay).resolve(strict=True)
    existing = [i for i, part in enumerate(argv) if part.endswith(destination) and argv[i - 1] == '-v']
    if existing:
        index, = existing
        argv[index] = str(overlay) + destination
    else:
        argv[entry:entry] = ['-v', str(overlay) + destination]
    (out / 'dp-sparse-overlay.sha256').write_text(hashlib.sha256(overlay.read_bytes()).hexdigest() + '\n')
if qli_work_overlay:
    overlay = Path(qli_work_overlay).resolve(strict=True)
    helper = tools / 'sglang_qli_candidate_work.py'
    (out / 'events/qli-work').mkdir()
    argv[entry:entry] = [
        '-v', f'{overlay}:/task/combined_qli/qli_local_preparation.py:ro',
        '-e', 'SGLANG_QLI_WORK_CAPTURE_DIR=/request-trace-events/qli-work',
    ]
    (out / 'qli-work-overlay.sha256').write_text(hashlib.sha256(overlay.read_bytes()).hexdigest() + '\n')
    (out / 'qli-work-helper.sha256').write_text(hashlib.sha256(helper.read_bytes()).hexdigest() + '\n')
if virtual_overlay:
    root = Path(virtual_overlay)
    original = {
        "qli_query_parallel.py": "7e195f671b2555889c397f248a1aec4960f8a64db614f7437ef0d87e6f029fd1",
        "qli_local_preparation.py": "6b0bdbf025679fe17f84486303f5c30fa652c23e60899edae973343da6476f14",
    }
    for filename, digest in original.items():
        assert hashlib.sha256((runtime / "combined_qli" / filename).read_bytes()).hexdigest() == digest
    files = (*original, "qli_virtual_pages.py", "sglang_qli_restore_virtual_indices.py")
    manifest = {}
    mounts = []
    for filename in files:
        destination = f':/task/combined_qli/{filename}:ro'
        overlay = root / filename
        manifest[filename] = hashlib.sha256(overlay.read_bytes()).hexdigest()
        existing = [i for i, part in enumerate(argv) if part.endswith(destination) and argv[i - 1] == '-v']
        if existing:
            index, = existing
            argv[index] = str(overlay) + destination
        else:
            mounts.extend(['-v', str(overlay) + destination])
    (out / 'events/qli-virtual-pages').mkdir()
    (out / 'qli-virtual-overlay.json').write_text(json.dumps(manifest, indent=2) + '\n')
    entry = argv.index('--entrypoint')
    argv[entry:entry] = [
        *mounts, '-e', 'SGLANG_QLI_VIRTUAL_PAGES=1', '-e', 'SGLANG_QLI_VIRTUAL_PAGES_VERIFY=1',
        '-e', 'SGLANG_QLI_VIRTUAL_PAGES_RECEIPTS_DIR=/request-trace-events/qli-virtual-pages',
    ]
argv[2:2] = ['--label', 'task=TASK-18', '--label', f'task18.run={name}']
(out / 'launch.sh').write_text(shlex.join(argv) + '\n')
PY

if [[ "$dry_run" == 1 ]]; then
  test -s "$out/launch.sh"
  if [[ -n "$virtual_overlay" ]]; then test -s "$out/qli-virtual-overlay.json"; fi
  python3 "$local_tools/run_sglang_mixed_trace_load.py" --runtime "$runtime" --trace-tools "$tools" \
    --input-tokens "$input_tokens" --rid "$rid" --out "$out/client" --check-inputs-only >"$out/dataset-preflight.json"
  exit 0
fi

cleanup() {
  if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
    docker stop --time 40 "$name" >/dev/null 2>&1 || true
    docker logs "$name" >"$out/docker.log" 2>&1 || true
    docker rm "$name" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM
bash "$out/launch.sh" >"$out/server.log" 2>&1 &
launch=$!
deadline=$((SECONDS + 3600))
until curl -fsS --noproxy '*' --max-time 8 http://127.0.0.1:18167/health >"$out/health.txt" 2>/dev/null; do
  kill -0 "$launch" && ((SECONDS < deadline)) || exit 76
  sleep 15
done
python3 "$ready" --engine sglang --container "$name" >"$out/ready.json"
python3 "$local_tools/run_sglang_mixed_trace_load.py" --runtime "$runtime" --trace-tools "$tools" \
  --input-tokens "$input_tokens" --rid "$rid" --out "$out/client"

shopt -s nullglob
for _ in {1..15}; do
  events=("$out/events/"scheduler-*.jsonl)
  ((${#events[@]} > 0)) && break
  sleep 2
done
((${#events[@]} > 0))
python3 "$tools/timeline.py" brief "$out/client/client.jsonl" "${events[@]}" --request-id "$rid" >"$out/brief.txt"
