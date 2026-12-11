#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -e "$1")
prior=$(realpath -e "$2")
archive=$(realpath -e "$3")
tools=$(realpath -e "$4")
datasets=$(realpath -e "$5")
model=$(realpath -e "$6")
pool=$(realpath -e "$7")
legacy=$(realpath -e "$8")
kv_cap=${9:-1100000}
[[ $kv_cap == 1100000 || $kv_cap == 800000 ]]
projection=${10:-resident}
[[ $projection == resident || $projection == streamed ]]
cd "$root"
exec {lease}>trial.lock
flock -n "$lease"
[[ ! -e trial.exit && ! -e candidate && $(cat "$prior/pair.exit") == 0 ]]

finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'restoring-verified-cold64-inputs\n' >trial.phase
[[ $(sha256sum "$archive" | cut -d ' ' -f 1) == 258f42735d25e34373ba7109fb7801f8ccb9a9a9551e77a66f04470227f67c81 ]]
python3 -B - "$prior" "$archive" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile

prior, archive = map(Path, sys.argv[1:])
pair = (prior / 'paired.json').read_bytes()
assert sha256(pair).hexdigest() == '9f5d46111d23ec0ed39cb06c19b69256a253a9a04ec2d6d6c99ad7853cd94915'
data = json.loads(pair)
assert data['matched_frozen_requests'] == 32 and data['compact_activation']['formal_layers_on_all_16_ranks'] == list(range(2, 20))
root = Path.cwd()
with tarfile.open(archive, 'r:gz') as source:
    members = source.getmembers()
    assert all((root / m.name).resolve().is_relative_to(root) and (m.isdir() or m.isfile()) for m in members)
    source.extractall(root, members)
PY
python3 -B "$tools/assemble_local_query_peer_delta.py" restore "$root" "$datasets" >peer-restore.json
python3 -B "$tools/rebind_local_query_peer_pair.py" "$root" "$model" >peer-rebind.json
PYTHONPATH="$tools" python3 -B - "$prior" "$kv_cap" <<'PY' >resident-probe-proof.json
import json
import shlex
from pathlib import Path
import subprocess
import sys

from fix_local_query_shadow_gate import stage
from stage_compact_formal_arm import BACKEND, FLAG, LOCAL_FLAG, PINS, digest

prior = Path(sys.argv[1])
kv_cap = int(sys.argv[2])
candidate = Path('candidate')
control_launch = shlex.split(Path('control/launch.sh').read_text())
prior_control = shlex.split((prior / 'control/launch.sh').read_text())
prior_compact = shlex.split((prior / 'candidate/launch.sh').read_text())
new_launch = shlex.split((candidate / 'launch.sh').read_text())
assert control_launch[-1] == prior_control[-1] == prior_compact[-1] == new_launch[-1]
assert LOCAL_FLAG in new_launch and FLAG not in new_launch and FLAG in prior_compact
proof = Path('resident-arm-proof.json')
pin = digest(candidate / BACKEND)
assert pin == PINS[BACKEND]
proof.write_text(json.dumps({'candidate_launch_sha256': digest(candidate / 'launch.sh'),
                            'altered_sources': {BACKEND.as_posix(): pin}}, indent=2) + '\n')
proof_data = stage(candidate, 'resident', proof)
if kv_cap != 1100000:
    spelling = '--max-total-tokens 1100000'
    replacement = f'--max-total-tokens {kv_cap}'
    assert control_launch[-1].count(spelling) == 1
    rebound = Path('peer-rebind.json')
    metadata = json.loads(rebound.read_bytes())
    for arm in (Path('control'), candidate):
        launch = arm / 'launch.sh'
        lines = shlex.split(launch.read_text())
        assert lines[-1] == control_launch[-1]
        lines[-1] = lines[-1].replace(spelling, replacement, 1)
        launch.write_text(shlex.join(lines) + '\n')
        review = arm / 'launch-review.json'
        data = json.loads(review.read_bytes())
        data['formal_launch_sha256'] = digest(launch)
        review.write_text(json.dumps(data, indent=2) + '\n')
        manifest = arm / 'inputs.sha256'
        entries = {path.strip(): value for value, path in
                   (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
        for path in (launch, review):
            entries[path.name] = digest(path)
        manifest.write_text(''.join(f'{entries[key]}  {key}\n' for key in sorted(entries)))
        subprocess.run(['bash', '-n', str(launch)], check=True)
        subprocess.run(['sha256sum', '--check', '--strict', '--quiet', manifest.name], cwd=arm, check=True)
        metadata[arm.name].update(rebound_launch_sha256=digest(launch), cached_inputs_sha256=digest(manifest))
    rebound.write_text(json.dumps(metadata, indent=2) + '\n')
    arm_proof = json.loads(proof.read_bytes())
    arm_proof.update(candidate_launch_sha256=metadata['candidate']['rebound_launch_sha256'],
                     candidate_inputs_sha256=metadata['candidate']['cached_inputs_sha256'])
    proof.write_text(json.dumps(arm_proof, indent=2) + '\n')
    proof_data['launch_sha256'] = arm_proof['candidate_launch_sha256']
    proof_data['control_launch_sha256'] = metadata['control']['rebound_launch_sha256']
proof_data['kv_tokens_per_dp'] = kv_cap
print(json.dumps(proof_data, indent=2))
PY
if [[ $projection == streamed ]]; then
    python3 -B "$root/stage_sglang_streamed_prefill_wqb.py" "$root/candidate" >streamed-wqb-binding.json
fi
roles=(candidate)
reference="$prior/control"
if (( kv_cap != 1100000 )); then
    roles=(control candidate)
    reference="$root/control"
fi
for role in "${roles[@]}"; do
    printf 'running-samehost-%s\n' "$role" >trial.phase
    arm="$root/$role"
    bash "$arm/run_sglang_a3_tail_formal.sh" "$arm" "$root/smoke-reference" \
        "$pool" "$legacy" "$root/readiness-recipe" "" 65536 >"$arm/pair-controller.log" 2>&1
    [[ $(cat "$arm/formal.exit") == 0 ]]
done
cmp -- "$reference/fixed-answer-65536.json" "$root/candidate/fixed-answer-65536.json"
printf 'formal-and-fixed-answers-passed\n' >trial.phase
