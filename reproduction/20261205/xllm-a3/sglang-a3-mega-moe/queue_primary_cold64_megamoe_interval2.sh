#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
reference=$(realpath -- "$2")
preceding=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
measured=$(realpath -- "$6")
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

[[ $(cat "$reference/formal.exit") == 0 && $(cat "$measured/queue.exit") == 0 ]]
measured_stage=$(realpath -- "$(cat "$measured/candidate.path")")
[[ "$measured_stage" == "$measured"/candidate.* ]]
printf '%s\n' \
    "10f00592acd006b876b021344ab43590dac85d80f459f8e53bebc52950edcfd7  $measured_stage/launch.sh" \
    "383bd06511aa3db0fc47d57e67f8bc631c562817daf3b55c72d29aa48fb2c750  $measured/primary-cold32-cold64-scoped-megamoe-sqlite.json" \
    "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057  $measured_stage/fixed-answer-65536.json" |
    sha256sum --check --strict
printf '%s\n' \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $reference/payload.tar.gz" \
    "fe47b2da8250fd224fd789395f81dc5fe6934afba3135cd87e5dfac69ed5c732  $reference/relocate_sglang_bounded_replay.py" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "5c39b1ecd845887074651b9b096aa03aacf52cf30a67efc93683b86927dd2494  $reference/inputs.sha256" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $reference/independent-sqlite.R5CPCz/export_sglang_receipt.py" |
    sha256sum --check --strict
sha256sum --check --strict upload.sha256
model=$(realpath -- "$(cat "$reference/model.path")")
(cd -- "$model" && sha256sum --check --strict --quiet "$reference/peer-support/model-controls.sha256")

control=$(mktemp -d "$job/control.XXXXXX")
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
for stage in "$control" "$candidate"; do
    tar --no-same-owner --touch -xzf "$reference/payload.tar.gz" -C "$stage"
    (cd -- "$stage" && sha256sum --check --strict --quiet transfer-files.sha256)
    cp -p -- "$reference/relocate_sglang_bounded_replay.py" "$reference/run_sglang_a3_tail_formal.sh" "$stage/"
    cp -a -- "$reference/peer-support" "$reference/smoke-reference" "$stage/"
    python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" >"$stage/relocation.json"
    printf '%s\n' "$model" >"$stage/model.path"
done
python3 -B bind_target_verify_graph_pair.py stage "$control" "$candidate" "$measured/graph-overlay" >launch-contrast.json
(
    cd -- "$candidate"
    awk '{print $2}' "$reference/inputs.sha256" | sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$candidate/runtime" \
        --model-path "$model" --profiles 65536 >aisbench-cold64-command-plan.json
)
python3 -B bind_target_verify_graph_pair.py verify "$control" "$candidate" "$measured/graph-overlay" >launch-contrast-live.json
python3 -B - "$measured_stage" "$candidate" <<'PYCODE' >interval-contrast.json
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

prior,candidate=map(Path,sys.argv[1:])

def normalized(stage):
    name=(stage/"name").read_text().strip()
    argv=shlex.split((stage/"launch.sh").read_text())
    return [arg.replace(str(stage),"<stage>").replace(name,"<container>") for arg in argv]

previous=normalized(prior)
before=normalized(candidate)
assert previous==before, "The prior scoring recipe and candidate base differ"
live=candidate/"launch.sh"
argv=shlex.split(live.read_text())
original=argv[-1]
old,new="--prefill-decode-interval 1","--prefill-decode-interval 2"
assert original.count(old)==1 and new not in original
argv[-1]=original.replace(old,new)
updated=(shlex.join(argv)+"\n").encode()
live.write_bytes(updated)
review_path=candidate/"launch-review.json"
review=json.loads(review_path.read_bytes())
review["formal_launch_sha256"]=sha256(updated).hexdigest()
review_path.write_text(json.dumps(review,indent=2)+"\n")
expected=before.copy()
expected[-1]=expected[-1].replace(old,new)
assert normalized(candidate)==expected
print(json.dumps({
    "reference_sha256":sha256((prior/"launch.sh").read_bytes()).hexdigest(),
    "candidate_sha256":sha256(updated).hexdigest(),
    "only_option":["--prefill-decode-interval",1,2],
},indent=2))
PYCODE
bash -n "$candidate/launch.sh"
printf 'waiting-for-primary-xllm-cold32-terminal\n' >queue.phase
pid=$(cat "$preceding/candidate.pid")
deadline=$((SECONDS+18000))
until [[ -s "$preceding/candidate.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/candidate.exit" ]] || exit 76
    ((SECONDS<deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/candidate.exit") == 0 ]] || exit 77

printf 'running-primary-cold64-scoped-megamoe-interval2\n' >queue.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$candidate/smoke-reference" "$pool" "$legacy" \
    "$candidate/peer-support/recipe" "" 65536 >formal-controller.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$measured_stage/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
report=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
python3 -B "$reference/independent-sqlite.R5CPCz/export_sglang_receipt.py" "$report" \
    --reference-tools "$candidate/runtime" --profiles 65536 >primary-cold64-scoped-megamoe-interval2-sqlite.json
printf 'primary-cold64-scoped-megamoe-interval2-formal-and-quality-verified\n' >queue.phase
