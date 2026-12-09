#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
comparison_root=$(realpath -- "$2")
payload=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
refill_slots=${6:-0}
qualified_combination=
case "$refill_slots" in
    0) ;;
    2)
        qualified_job=$(realpath -e -- "${7:?Expected the qualified combination}")
        [[ $(cat "$qualified_job/queue.exit") == 0 ]]
        qualified_combination=$(realpath -e -- "$(cat "$qualified_job/candidate.path")")
        [[ "$qualified_combination" == "$qualified_job/"candidate.* ]]
        printf '%s\n' \
            "4f24e95b5083d42a424ed6610199bd8c72d5f42364207d63e7e072736fec5b40  $qualified_combination/launch.sh" \
            "ae40c2e183b9e7145890851c782577a9aaaed4420b514f1e8c25b1fa22f08be8  $qualified_job/combined-cold128-sqlite.json" \
            "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a  $qualified_combination/fixed-answer-131072.json" |
            sha256sum --check --strict
        ;;
    *) exit 64 ;;
esac
profile=131072
expected_sqlite=c3039b7fd50bbbe52a68f6b526177f18f5facfad1305f1697260cc1415818fe0
expected_launch=0ee67bc0b6a75f46374eb0bfd524bee9930b6e8e1d2bcc10c9a493ac0d133211
expected_inputs=803e0f72280f442d54e224b980a8a2cd01e7109deafa3574e8c03b8142c978f7
run_phase=running-cold128-rotated-engram-scoped-megamoe
if [[ "$refill_slots" == 2 ]]; then
    run_phase=running-cold128-min-free-slots-2
fi
label="cold$((profile / 1024))"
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

[[ $(cat "$comparison_root/pair.exit") == 0 ]]
reference=$(realpath -- "$(cat "$comparison_root/candidate.path")")
[[ "$reference" == "$comparison_root/"* && $(cat "$reference/formal.exit") == 0 ]]
printf '%s\n' \
    "$expected_sqlite  $reference/independent-$label.json" \
    "$expected_launch  $reference/launch.sh" \
    "$expected_inputs  $reference/inputs.sha256" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $comparison_root/export_sglang_receipt.py" \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $payload" |
    tee frozen-reference.sha256 | sha256sum --check --strict
sha256sum --check --strict upload.sha256
control=$(cat "$comparison_root/control.path")
python3 -B "$comparison_root/bind_target_verify_graph_pair.py" verify \
    "$control" "$reference" "$comparison_root/graph-overlay" >megamoe-verified.json
model=$(realpath -- "$(cat "$reference/model.path")")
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

cpu_extension=runtime/compat/probe_g5/home/.cache/torch_extensions/py312_cpu/mhc_post
(
    cd -- "$reference/$cpu_extension"
    test ! -e lock
    sha256sum --check --strict --quiet "$comparison_root/mhc-host-seed.sha256"
)
mkdir -p "$stage/$cpu_extension"
while read -r _ file; do
    cp -p -- "$reference/$cpu_extension/$file" "$stage/$cpu_extension/"
done <"$comparison_root/mhc-host-seed.sha256"
(cd -- "$stage/$cpu_extension" && sha256sum --check --strict --quiet "$comparison_root/mhc-host-seed.sha256")

provider="$stage/runtime/compat/runtime"
python3 -B prepare_sglang_rotated_engram_fusion.py "$provider/g33/engram_npu_uva.py" \
    "$provider/g31/engram_gate_a3.py" gate-candidate --epilogue-only >gate-candidate.json
printf '%s\n' \
    '6e1dd3b02ad3a340c2b1203e86ef7193c33816517076498d708616470fd94387  gate-candidate/engram_npu_uva.py' \
    '546e9dac51436d31d47bdd459bc4cdd0c41dbc8e7c453e27fa3da57dcc684de5  gate-candidate/engram_gate_a3.py' |
    sha256sum --check --strict
cp -- gate-candidate/engram_npu_uva.py "$provider/g33/engram_npu_uva.py"
cp -- gate-candidate/engram_gate_a3.py "$provider/g31/engram_gate_a3.py"

python3 -B - "$reference" "$stage" "$refill_slots" "$qualified_combination" <<'PY' >launch-change.json
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

reference, stage = map(Path, sys.argv[1:3])
refill_slots = int(sys.argv[3])
flag = "SGLANG_NPU_FUSED_ROTATED_ENGRAM_GATE"
before = (reference / "name").read_text().strip()
after = (stage / "name").read_text().strip()
old_launch = (reference / "launch.sh").read_bytes()
review = json.loads((stage / "launch-review.json").read_bytes())
old_review = json.loads((reference / "launch-review.json").read_bytes())
for key in ("baseline_launch_sha256", "input_manifest_sha256", "measured_source_manifest_sha256"):
    if review[key] != old_review[key]:
        raise ValueError("The retained cold 128K inputs do not match the clean payload")
argv = [item.replace(str(reference), str(stage)).replace(before, after)
        for item in shlex.split(old_launch.decode())]
assert not any(item.startswith(flag + "=") for item in argv)
index = argv.index("--entrypoint")
argv[index:index] = ["-e", f"{flag}=1"]
option = [flag,1]
if refill_slots:
    qualified = Path(sys.argv[4])
    qualified_name = (qualified / "name").read_text().strip()
    frozen = [
        item.replace(str(qualified), str(stage)).replace(qualified_name, after)
        for item in shlex.split((qualified / "launch.sh").read_text())
    ]
    if argv != frozen:
        raise ValueError("Expected the same qualified rotation and MegaMoE launch")
    key = "--min-free-slots-delay"
    if any(arg.startswith(key) for arg in shlex.split(argv[-1])):
        raise ValueError("Expected the default unconfigured refill gate")
    anchor = "--prefill-decode-interval 1 "
    if argv[-1].count(anchor) != 1:
        raise ValueError("Expected the pinned original prefill/decode cadence")
    old_launch = (qualified / "launch.sh").read_bytes()
    argv[-1] = argv[-1].replace(anchor, anchor + f"{key} {refill_slots} ", 1)
    option = [key, refill_slots]
updated = (shlex.join(argv) + "\n").encode()
(stage / "launch.sh").write_bytes(updated)
review["formal_launch_sha256"] = sha256(updated).hexdigest()
(stage / "launch-review.json").write_text(json.dumps(review, indent=2) + "\n")
print(json.dumps({"baseline_sha256": sha256(old_launch).hexdigest(),
                  "combined_sha256": review["formal_launch_sha256"],
                  "only_new_option": option}, indent=2))
PY
if [[ "$refill_slots" == 2 ]]; then
    python3 -B - "$job/prepare_cann93_formal_stage.py" "$stage/runtime" <<'PY'
from pathlib import Path
from runpy import run_path
import sys

run_path(sys.argv[1])["prepare_jsonl_readers"](Path(sys.argv[2]))
PY
fi
(
    cd -- "$stage"
    {
        awk '{print $2}' "$reference/inputs.sha256"
        printf '%s\n' runtime/compat/runtime/g33/engram_npu_uva.py runtime/compat/runtime/g31/engram_gate_a3.py
    } | sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$stage/runtime" \
        --model-path "$model" --profiles "$profile" >"aisbench-$label-command-plan.json"
)
printf '%s\n' "$run_phase" >queue.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
    "$stage/peer-support/recipe" "" "$profile" >formal-controller.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp "$reference/fixed-answer-$profile.json" "$stage/fixed-answer-$profile.json"
grep -qF 'V41_A3_FUSED_ROTATED_ENGRAM_EPILOGUE_ACTIVE' "$stage/docker.log"
result=$(find "$stage/runtime/results/sglang" -name accepted_phases.json -printf '%h\n' -quit)
receipt="combined-$label-sqlite.json"
if [[ "$refill_slots" == 2 ]]; then
    receipt="min-free-slots-2-$label-sqlite.json"
fi
python3 -B "$comparison_root/export_sglang_receipt.py" "$result" --reference-tools "$stage/runtime" \
    --profiles "$profile" >"$receipt"
printf '%s-formal-and-quality-verified\n' "$label" >queue.phase
