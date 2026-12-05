#!/usr/bin/env bash
set -euo pipefail

recipient=${1:?Prefill host is required}
destination=${2:?Dedicated Prefill task directory is required}
runtime=$(realpath -- "${3:?Verified native vLLM runtime is required}")
[[ "$recipient" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]
[[ "$destination" =~ ^/data/[[:alnum:]_./-]+/task-18-pd-prefill\.[[:alnum:]]+$ ]]
[[ -s "$runtime/datasets/manifest.json" && -s "$runtime/configs/weight_control_hashes.json" ]]

ssh=(ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o NumberOfPasswordPrompts=0 -o ConnectTimeout=5 "root@$recipient")
"${ssh[@]}" -n "cd '$destination'; test -d recipe && mkdir -m 0700 pd-client.next"
ionice -c 3 nice -n 15 tar --dereference -C "$runtime" -cf - datasets configs \
  validate_requests.py verify_timestamps.py accept_completed_native_profiles.py \
  analyze_aisbench_results.py analyze_stream_timeline.py |
  "${ssh[@]}" "cd '$destination/pd-client.next' && umask 077 && tar -xf - --no-same-owner --no-same-permissions"
"${ssh[@]}" "cd '$destination' && bash -s" <<'VERIFY'
set -euo pipefail
python3 -B - <<'PY'
import hashlib
import importlib
import json
import sys
from pathlib import Path

root = Path('pd-client.next').resolve()
profiles = json.loads((root / 'datasets/manifest.json').read_bytes())['profiles']
assert len(profiles) == 8
for profile in profiles:
    recorded_path = profile['path']
    assert recorded_path.startswith('/task/datasets/')
    path = (root / recorded_path.removeprefix('/task/')).resolve(strict=True)
    assert path.is_relative_to(root / 'datasets')
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    assert digest.hexdigest() == profile['sha256'], path.name

for length in (32768, 65536, 131072, 262144):
    for phase in ('warmup', 'formal'):
        config = root / 'configs' / f'aisbench_vllm_{phase}_{length}.py'
        assert config.read_text().count('host_port=18168') == 1, config.name
sys.path.insert(0, str(root))
for name in ('validate_requests', 'verify_timestamps', 'accept_completed_native_profiles', 'analyze_aisbench_results'):
    assert Path(importlib.import_module(name).__file__).is_relative_to(root)
print('Eight original dataset SHA-256 values and eight vLLM AISBench configurations verified')
PY
mv -- pd-client.next pd-client
VERIFY
