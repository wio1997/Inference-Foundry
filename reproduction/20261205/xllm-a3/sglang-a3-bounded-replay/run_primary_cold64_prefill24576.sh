#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
payload=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
relay_pid=${6:?Current archive relay PID required}
cd -- "$job"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict upload.sha256
[[ $(cat "$control/queue.exit") == 0 ]]
reference=$(realpath -e -- "$(cat "$control/candidate.path")")
[[ "$reference" == "$control/"* && $(cat "$reference/formal.exit") == 0 ]]
printf '%s\n' \
    "d72f0703234af0c76640c2110b9899372ba93cf5e07105268671533d2255d1e2  $control/primary-cold64-scoped-megamoe-interval2-sqlite.json" \
    "fc381aea1b740e47819a33a37c620fefe05f18f561f79f1159081522ca6d62d0  $reference/launch.sh" \
    "55b05ead4297e5f675c9362904744904ae9edbeb7cc8840ba5a97cc63ae864f2  $reference/inputs.sha256" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057  $reference/fixed-answer-65536.json" \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $payload" |
    sha256sum --check --strict
model=$(realpath -e -- "$(cat "$reference/model.path")")
(cd -- "$model" && sha256sum --check --strict --quiet "$reference/peer-support/model-controls.sha256")

stage=$(mktemp -d -- "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
tar --no-same-owner --touch -xzf "$payload" -C "$stage"
(cd -- "$stage" && sha256sum --check --strict --quiet transfer-files.sha256)
cp -p -- "$reference/relocate_sglang_bounded_replay.py" "$reference/run_sglang_a3_tail_formal.sh" "$stage/"
cp -a -- "$reference/peer-support" "$reference/smoke-reference" "$stage/"
python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" >"$stage/relocation.json"
printf '%s\n' "$model" >"$stage/model.path"

python3 -B - "$reference" "$stage" >launch-change.json <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

reference, stage = map(Path, sys.argv[1:])
prior = json.loads((reference / 'launch-review.json').read_bytes())
review_file = stage / 'launch-review.json'
review = json.loads(review_file.read_bytes())
for key in ('baseline_launch_sha256', 'input_manifest_sha256', 'measured_source_manifest_sha256'):
    if review[key] != prior[key]:
        raise ValueError(f'Frozen reference asset differs: {key}')
old = (reference / 'launch.sh').read_bytes()
before = (reference / 'name').read_text().strip()
after = (stage / 'name').read_text().strip()
argv = [word.replace(str(reference), str(stage)).replace(before, after)
        for word in shlex.split(old.decode())]
original, replacement = '--chunked-prefill-size 32768', '--chunked-prefill-size 24576'
assert argv[-1].count(original) == 1 and argv[-1].count('--prefill-decode-interval 2') == 1
assert argv.count('SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY=1') == 1
argv[-1] = argv[-1].replace(original, replacement)
idx = argv.index('--entrypoint')
argv[idx:idx] = ['-e', 'SGLANG_QLI_LOCAL_WARM_ROWS=6144']
launch = (shlex.join(argv) + '\n').encode()
(stage / 'launch.sh').write_bytes(launch)
review['formal_launch_sha256'] = sha256(launch).hexdigest()
review_file.write_text(json.dumps(review, indent=2) + '\n')
print(json.dumps({'baseline_sha256': sha256(old).hexdigest(), 'candidate_sha256': review['formal_launch_sha256'],
                  'prefill_chunk_total': [32768, 24576], 'prefill_chunk_per_dp': [8192, 6144]}, indent=2))
PY

python3 -B "$job/prepare_cold64_prefill_geometry.py" "$stage" >geometry.sha256.json
mhc=runtime/compat/probe_g5/home/.cache/torch_extensions/py312_cpu/mhc_post
[[ ! -e "$reference/$mhc/lock" ]]
mkdir -p -- "$stage/$mhc"
(cd -- "$reference/$mhc" && sha256sum build.ninja mhc_post.o mhc_post.so .ninja_deps .ninja_log) >mhc-host-seed.sha256
for file in build.ninja mhc_post.o mhc_post.so .ninja_deps .ninja_log; do
    cp -p -- "$reference/$mhc/$file" "$stage/$mhc/$file"
done
(cd -- "$stage/$mhc" && sha256sum --check --strict --quiet "$job/mhc-host-seed.sha256")
(
    cd -- "$stage"
    { awk '{print $2}' "$reference/inputs.sha256"; python3 -c 'import json; import sys; print("\n".join(json.load(open(sys.argv[1]))))' "$job/geometry.sha256.json"; } |
        sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$stage/runtime" \
        --model-path "$model" --profiles 65536 >aisbench-cold64-command-plan.json
)

printf 'waiting-for-xllm-archive-relay\n' >queue.phase
deadline=$((SECONDS+7200))
while ps -o stat= -p "$relay_pid" | grep -qE '^[^Z]*[RSDIT]'; do
    (( SECONDS < deadline )) || exit 75
    sleep 15
done
printf 'running-cold64-scoped-megamoe-interval2-prefill24576\n' >queue.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
    "$stage/peer-support/recipe" "" 65536 >formal-controller.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp "$reference/fixed-answer-65536.json" "$stage/fixed-answer-65536.json"
result=$(find "$stage/runtime/results/sglang" -name accepted_phases.json -printf '%h\n' -quit)
python3 -B "$job/export_sglang_receipt.py" "$result" --reference-tools "$stage/runtime" \
    --profiles 65536 >primary-cold64-prefill24576-sqlite.json.next
mv -- primary-cold64-prefill24576-sqlite.json.next primary-cold64-prefill24576-sqlite.json
printf 'cold64-prefill24576-formal-and-quality-verified\n' >queue.phase
