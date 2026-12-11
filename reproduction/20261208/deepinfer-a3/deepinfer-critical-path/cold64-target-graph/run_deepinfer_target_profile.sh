#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
cd "$job"
[[ ! -e trace.exit && ! -e run_instrumented.sh ]]
python3 -B - <<'PY'
from hashlib import sha256
from pathlib import Path

p = Path('run_deepinfer_cold64_step_trace.sh')
raw = p.read_bytes()
if sha256(raw).hexdigest() != 'a996a7a5267206a0e79ed47b1f36fe95650d7501126192808f3eed1fc73f98fb':
    raise ValueError('Expected the recovered 64K trace launcher')
source = raw.decode()
anchor = 'bash -n arm/launch.sh\n'
if source.count(anchor) != 1:
    raise ValueError('Unexpected pinned launcher validation point')
source = source.replace(anchor, 'python3 -B stage_deepinfer_target_profile.py arm/packed-source arm/launch.sh >target-binding.json\n' + anchor)
Path('run_instrumented.sh').write_text(source)
PY
bash -n run_instrumented.sh
python3 -B arm_deepinfer_target_profile.py "$job" >target-arm.log 2>&1 &
arm_pid=$!
printf '%s\n' "$arm_pid" >target-arm.pid
bash run_instrumented.sh "$@"
wait "$arm_pid"
