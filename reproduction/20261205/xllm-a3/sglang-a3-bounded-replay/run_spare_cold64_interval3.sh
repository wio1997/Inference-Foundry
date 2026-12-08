#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
pair=$(realpath -e -- "$2")
payload=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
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

printf 'checking-frozen-cold64-reference\n' >queue.phase
[[ $(cat "$pair/pair.exit") == 0 ]]
reference=$(realpath -e -- "$(cat "$pair/candidate.path")")
[[ "$reference" == "$pair/"candidate.* && $(cat "$reference/formal.exit") == 0 ]]
printf '%s\n' \
    "917fd50bbba7baef3397ad2f0b46452fa2791d28ed228aa0c55f6acea207e397  $reference/independent-cold64.json" \
    "bbd5b1ad9566db198269004207965138d20cbf9ab60c9445a8588fde5da0699d  $reference/launch.sh" \
    "fcb1ae231af570f0e48e00f5d8524534a2fb9b325071f5f46ca6abc71ad7ae75  $reference/inputs.sha256" \
    "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057  $reference/fixed-answer-65536.json" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $pair/export_sglang_receipt.py" \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $payload" |
    tee frozen-reference.sha256 | sha256sum --check --strict
sha256sum --check --strict upload.sha256
python3 -B "$pair/bind_target_verify_graph_pair.py" verify \
    "$(cat "$pair/control.path")" "$reference" "$pair/graph-overlay" >scoped-megamoe-verified.json
model=$(realpath -e -- "$(cat "$reference/model.path")")
(cd -- "$model" && sha256sum --check --strict --quiet "$reference/peer-support/model-controls.sha256")

stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
tar --no-same-owner --touch -xzf "$payload" -C "$stage"
(cd -- "$stage" && sha256sum --check --strict --quiet transfer-files.sha256)
cp -p -- "$reference/relocate_sglang_bounded_replay.py" "$reference/run_sglang_a3_tail_formal.sh" "$stage/"
cp -a -- "$reference/peer-support" "$reference/smoke-reference" "$stage/"
python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" \
    --model-root "$model" --model-controls "$reference/peer-support/model-controls.sha256" >"$stage/relocation.json"
printf '%s\n' "$model" >"$stage/model.path"

mhc=runtime/compat/probe_g5/home/.cache/torch_extensions/py312_cpu/mhc_post
test ! -e "$reference/$mhc/lock"
(cd -- "$reference/$mhc" && sha256sum --check --strict --quiet "$pair/mhc-host-seed.sha256")
mkdir -p -- "$stage/$mhc"
while read -r _ file; do
    [[ "$file" =~ ^[.a-zA-Z0-9_]+$ && -f "$reference/$mhc/$file" && ! -L "$reference/$mhc/$file" ]]
    cp -p -- "$reference/$mhc/$file" "$stage/$mhc/$file"
done <"$pair/mhc-host-seed.sha256"
(cd -- "$stage/$mhc" && sha256sum --check --strict --quiet "$pair/mhc-host-seed.sha256")

python3 -B - "$reference" "$stage" <<'PY' >launch-change.json
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

reference, stage = map(Path, sys.argv[1:])
reference_name = (reference / "name").read_text().strip()
stage_name = (stage / "name").read_text().strip()
previous = (reference / "launch.sh").read_bytes()
review_path = stage / "launch-review.json"
review = json.loads(review_path.read_bytes())
prior_review = json.loads((reference / "launch-review.json").read_bytes())
for key in ("baseline_launch_sha256", "input_manifest_sha256", "measured_source_manifest_sha256"):
    if review[key] != prior_review[key]:
        raise ValueError(f"Frozen cold 64K serving input differs: {key}")
argv = [arg.replace(str(reference), str(stage)).replace(reference_name, stage_name)
        for arg in shlex.split(previous.decode())]
assert argv.count("SGLANG_DSV41_ROUTED_MEGA_MOE=1") == 1
assert argv.count("SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY=1") == 1
assert not any(arg.startswith("SGLANG_NPU_FUSED_ROTATED_ENGRAM_GATE=") for arg in argv)
flag = "--prefill-decode-interval"
assert argv[-1].count(flag + " ") == 1
assert shlex.split(argv[-1])[shlex.split(argv[-1]).index(flag) + 1] == "1"
argv[-1] = argv[-1].replace(flag + " 1", flag + " 3", 1)
updated = (shlex.join(argv) + "\n").encode()
(stage / "launch.sh").write_bytes(updated)
review["formal_launch_sha256"] = sha256(updated).hexdigest()
review_path.write_text(json.dumps(review, indent=2) + "\n")
print(json.dumps({"baseline_sha256": sha256(previous).hexdigest(),
                  "candidate_sha256": review["formal_launch_sha256"],
                  "only_option": [flag, 1, 3]}, indent=2))
PY
(
    cd -- "$stage"
    awk '{print $2}' "$reference/inputs.sha256" | sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$stage/runtime" \
        --model-path "$model" --profiles 65536 >aisbench-cold64-command-plan.json
)

printf 'running-spare-cold64-scoped-megamoe-interval3\n' >queue.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
    "$stage/peer-support/recipe" "" 65536 >formal-controller.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-65536.json" "$stage/fixed-answer-65536.json"
report=$(find "$stage/runtime/results/sglang" -name accepted_phases.json -printf '%h\n' -quit)
test -n "$report"
python3 -B "$pair/export_sglang_receipt.py" "$report" --reference-tools "$stage/runtime" \
    --profiles 65536 >spare-cold64-scoped-megamoe-interval3-sqlite.json.next
mv -- spare-cold64-scoped-megamoe-interval3-sqlite.json.next spare-cold64-scoped-megamoe-interval3-sqlite.json
printf 'spare-cold64-interval3-formal-and-quality-verified\n' >queue.phase
