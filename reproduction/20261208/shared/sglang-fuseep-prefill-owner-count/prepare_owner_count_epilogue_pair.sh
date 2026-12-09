#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
base=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
packages=$(realpath -e -- "$4")
clone=$(realpath -e -- "$5")
bind=$(realpath -e -- "$6")
profile=${7:-32768}
case "$profile" in
    32768)
        reference_sha=48439cbaf2b2d3cca77d53a824f0368ec7a767473d1095172142c549c62b44d6
        fixed_sha=2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5
        ;;
    65536)
        reference_sha=be3c1002031383767f63b8da396bbb1a574e0283abe0c471f6af75df4efb29e7
        fixed_sha=bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057
        ;;
    *) exit 64 ;;
esac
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

printf '%s\n' \
    "$reference_sha  $reference/launch.sh" \
    "$fixed_sha  $reference/fixed-answer-$profile.json" \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $base/payload.tar.gz" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $base/run_sglang_a3_tail_formal.sh" |
    sha256sum --check --strict
model=$(realpath -e -- "$(cat "$base/model.path")")
(cd -- "$model" && sha256sum --check --quiet --strict "$base/peer-support/model-controls.sha256")
printf '{"control_launch_sha256_at_relocated_root":"%s"}\n' "$reference_sha" >reference-launch.json

for split in 22 5; do
    stage=$(mktemp -d "$job/candidate-split-$split.XXXXXX")
    tar --no-same-owner --touch -xzf "$base/payload.tar.gz" -C "$stage"
    (cd -- "$stage" && sha256sum --check --quiet --strict transfer-files.sha256)
    cp -p -- "$base/run_sglang_a3_tail_formal.sh" "$stage/"
    cp -a -- "$base/peer-support" "$base/smoke-reference" "$stage/"
    printf '%s\n' "$model" >"$stage/model.path"
    python3 -B "$clone" "$reference" "$stage" reference-launch.json >"clone-$split.json"
    provider="$packages/extracted-$split/packages/vendors/custom_transformer"
    python3 -B "$bind" "$stage/launch.sh" "$packages/split-$split.run" "$provider" \
        "$stage/epilogue-provider-overlay" "$split" --profile "$profile" >"bind-$split.json"
    mv -- "$stage/epilogue-provider-overlay/launch.sh" "$stage/launch.sh"
    (
        cd -- "$stage"
        python3 -B - <<'PY'
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


launch = Path('launch.sh')
review = Path('launch-review.json')
record = json.loads(review.read_text())
record['formal_launch_sha256'] = digest(launch)
review.write_text(json.dumps(record, indent=2) + '\n')
manifest = Path('inputs.sha256')
entries = []
for line in manifest.read_text().splitlines():
    previous, name = line.split(maxsplit=1)
    path = Path(name)
    current = digest(path) if path in (launch, review) else previous
    entries.append(f'{current}  {name}')
guard = Path('epilogue-provider-overlay/fuseep_dsv41.py')
entries.append(f'{digest(guard)}  {guard}')
manifest.write_text('\n'.join(entries) + '\n')
PY
        sha256sum --check --quiet --strict inputs.sha256
        bash -n launch.sh
        python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$stage/runtime" \
            --model-path "$model" --profiles "$profile" >aisbench-short-command-plan.json
        sha256sum launch.sh >prepared-launch.sha256
    )
    printf '%s\n' "$stage" >"candidate-split-$split.path"
done

python3 -B - "$packages" "$profile" <<'PY' >pair-launch-check.json
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys


bundle = Path(sys.argv[1])
normalized = {}
for split in (22, 5):
    stage = Path(Path(f'candidate-split-{split}.path').read_text().strip())
    parts = shlex.split((stage / 'launch.sh').read_text())
    name = (stage / 'name').read_text().strip()
    provider = f'{bundle}/extracted-{split}/packages/vendors/custom_transformer'
    if len([part for part in parts if part.startswith(provider + ':')]) != 1:
        raise ValueError('Expected one read-only packaged provider mount')
    normalized[split] = [part.replace(str(stage), '/{stage}').replace(name, '{name}')
                         .replace(provider, '/{provider}') for part in parts]
if normalized[22] != normalized[5]:
    raise ValueError('The paired model or container settings differ')
print(json.dumps({'profile': int(sys.argv[2]), 'epilogue_splits': [22, 5],
                  'normalized_launch_sha256': sha256(shlex.join(normalized[5]).encode()).hexdigest(),
                  'scope': 'Formal staging and launch comparison only.'}, indent=2))
PY
