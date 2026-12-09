#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
base=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
trace=$(realpath -e -- "$4")
clone=$(realpath -e -- "$5")
cd -- "$job"
exec {lock}>prepare.lock
flock -n "$lock"
[[ ! -e prepare.exit && $(cat "$reference/formal.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >prepare.exit.next
    mv -f -- prepare.exit.next prepare.exit
}
trap finish EXIT

base_launch=48439cbaf2b2d3cca77d53a824f0368ec7a767473d1095172142c549c62b44d6
printf '%s\n' \
    "$base_launch  $reference/launch.sh" \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $base/payload.tar.gz" \
    "105805969fb87b4be826831524c75e8d0c80667d8fdad1b9c8a294254250e085  $trace/sglang_scheduler_trace.py" \
    "f6d8f9105d002c662a3eed8f06f9d127cc7fb2ebf02b4178277a34ea8e5302f7  $trace/scheduler.py" |
    sha256sum --check --strict
model=$(realpath -e -- "$(cat "$base/model.path")")
printf '{"control_launch_sha256_at_relocated_root":"%s"}\n' "$base_launch" >reference-launch.json
stage=$(mktemp -d "$job/candidate.XXXXXX")
tar --no-same-owner --touch -xzf "$base/payload.tar.gz" -C "$stage"
(cd -- "$stage" && sha256sum --check --quiet --strict transfer-files.sha256)
printf '%s\n' "$model" >"$stage/model.path"
python3 -B "$clone" "$reference" "$stage" reference-launch.json >rebased-launch.json
mkdir -- "$stage/trace-overlay" "$stage/runtime/request-trace"
cp -p -- "$trace/scheduler.py" "$trace/sglang_scheduler_trace.py" "$stage/trace-overlay/"
python3 -B - "$stage" "$trace/trace-target.json" >trace-launch.json <<'PY'
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


stage, target = map(Path, sys.argv[1:])
path = stage / 'launch.sh'
args = shlex.split(path.read_text())
original_sha = digest(path)
which, = (i for i, x in enumerate(args) if x.endswith('/managers/scheduler.py:ro'))
old, dest, mode = args[which].split(':')
assert digest(Path(old)) == '1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990'
assert any(x.startswith('PYTHONPATH=') and '/sgl-workspace/sglang/python' in x.partition('=')[2].split(':') for x in args)
rid = json.loads(target.read_bytes())['target_request_id']
assert re.fullmatch(r'[A-Za-z0-9._-]{1,128}', rid)
trace = stage / 'trace-overlay'
args[which] = f'{trace / "scheduler.py"}:{dest}:{mode}'
image = args.index('sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517')
args[image:image] = [
    '-v', f'{trace / "sglang_scheduler_trace.py"}:/sgl-workspace/sglang/python/sglang_scheduler_trace.py:ro',
    '-e', f'SGLANG_REQUEST_TRACE_RID={rid}',
    '-e', 'SGLANG_REQUEST_TRACE_DIR=/task/request-trace',
]
path.write_text(shlex.join(args) + '\n')
review = stage / 'launch-review.json'
r = json.loads(review.read_bytes())
r['formal_launch_sha256'] = digest(path)
review.write_text(json.dumps(r, indent=2) + '\n')
manifest = stage / 'inputs.sha256'
lines = []
for line in manifest.read_text().splitlines():
    previous, name = line.split(maxsplit=1)
    current = digest(stage / name) if name in {'launch.sh', 'launch-review.json'} else previous
    lines.append(f'{current}  {name}')
for p in sorted(trace.iterdir()):
    compile(p.read_bytes(), str(p), 'exec')
    lines.append(f'{digest(p)}  {p.relative_to(stage)}')
manifest.write_text('\n'.join(lines) + '\n')
print(json.dumps({'scope': 'Diagnostic launch preflight. Requires the marked input replay to collect host steps.',
                  'source_launch_sha256': original_sha, 'trace_launch_sha256': digest(path),
                  'trace_target_sha256': digest(target), 'target_request_id': rid}, indent=2))
PY
(cd -- "$stage" && sha256sum --check --quiet --strict inputs.sha256 && bash -n launch.sh)
printf '%s\n' "$stage" >candidate.path
