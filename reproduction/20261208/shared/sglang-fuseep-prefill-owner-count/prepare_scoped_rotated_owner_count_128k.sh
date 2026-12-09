#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
base=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
ep16=$(realpath -e -- "$4")
clone=$(realpath -e -- "$5")
renderer=$(realpath -e -- "$6")
binder=$(realpath -e -- "$7")
cd -- "$job"
exec {lock}>prepare.lock
flock -n "$lock"
[[ ! -e prepare.exit && $(cat "$reference/formal.exit") == 0 && $(cat "$ep16/queue.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >prepare.exit.next
    mv -f -- prepare.exit.next prepare.exit
}
trap finish EXIT

reference_launch=6b2004264a4e5fe5b558ec2cb32dbf8533950dad433c214475883aa84c84b7db
printf '%s\n' \
    "$reference_launch  $reference/launch.sh" \
    "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a  $reference/fixed-answer-131072.json" \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $base/payload.tar.gz" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $base/run_sglang_a3_tail_formal.sh" |
    sha256sum --check --strict
(cd -- "$ep16" && sha256sum --check --strict --quiet fixture.sha256)
model=$(realpath -e -- "$(cat "$base/model.path")")
(cd -- "$model" && sha256sum --check --quiet --strict "$base/peer-support/model-controls.sha256")
printf '{"control_launch_sha256_at_relocated_root":"%s"}\n' "$reference_launch" >reference-launch.json

stage=$(mktemp -d "$job/candidate.XXXXXX")
tar --no-same-owner --touch -xzf "$base/payload.tar.gz" -C "$stage"
(cd -- "$stage" && sha256sum --check --quiet --strict transfer-files.sha256)
cp -p -- "$base/run_sglang_a3_tail_formal.sh" "$stage/"
cp -a -- "$base/peer-support" "$base/smoke-reference" "$stage/"
printf '%s\n' "$model" >"$stage/model.path"
python3 -B "$clone" "$reference" "$stage" reference-launch.json >rebased-launch.json
wrapper=$(python3 -B - "$stage/launch.sh" <<'PY'
from pathlib import Path
import shlex
import sys

args = shlex.split(Path(sys.argv[1]).read_text())
source, = (x.split(':', 1)[0] for x in args if x.endswith('/npu/moe/fuseep_dsv41.py:ro'))
print(source)
PY
)
mkdir -- "$stage/owner-count-overlay"
python3 -B "$renderer" "$wrapper" "$stage/owner-count-overlay/fuseep_dsv41.py" >owner-wrapper.json
cp -p -- "$ep16/fuseep_owner_counts.py" "$stage/owner-count-overlay/"
python3 -B "$binder" "$stage" 131072 --scoped-128 >candidate-launch.json
(
    cd -- "$stage"
    python3 -B - <<'PY'
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


review = Path('launch-review.json')
record = json.loads(review.read_text())
record['formal_launch_sha256'] = digest('launch.sh')
review.write_text(json.dumps(record, indent=2) + '\n')
manifest = Path('inputs.sha256')
entries = []
for line in manifest.read_text().splitlines():
    digest_before, name = line.split(maxsplit=1)
    current = digest(name) if name in {'launch.sh', 'launch-review.json'} else digest_before
    entries.append(f'{current}  {name}')
for name in ('owner-count-overlay/fuseep_dsv41.py', 'owner-count-overlay/fuseep_owner_counts.py'):
    entries.append(f'{digest(name)}  {name}')
manifest.write_text('\n'.join(entries) + '\n')
PY
    sha256sum --check --quiet --strict inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$stage/runtime" \
        --model-path "$model" --profiles 131072 >aisbench-short-command-plan.json
    sha256sum launch.sh >prepared-launch.sha256
)
printf '%s\n' "$stage" >candidate.path
