#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
comparison_root=$(realpath -- "$2")
payload=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
profile=131072
expected_sqlite=ae40c2e183b9e7145890851c782577a9aaaed4420b514f1e8c25b1fa22f08be8
expected_launch=4f24e95b5083d42a424ed6610199bd8c72d5f42364207d63e7e072736fec5b40
expected_inputs=d9eb86fb4f46760ac9cad2d602d4dd21608183f401715ba78e4d6ea82469a00c
run_phase=running-spare-cold128-scoped-megamoe-rotation-prefill40960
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

[[ $(cat "$comparison_root/queue.exit") == 0 ]]
reference=$(realpath -- "$(cat "$comparison_root/candidate.path")")
[[ "$reference" == "$comparison_root/"* && $(cat "$reference/formal.exit") == 0 ]]
printf '%s\n' \
    "$expected_sqlite  $comparison_root/combined-cold128-sqlite.json" \
    "$expected_launch  $reference/launch.sh" \
    "$expected_inputs  $reference/inputs.sha256" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $job/export_sglang_receipt.py" \
    "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a  $reference/fixed-answer-131072.json" \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $payload" |
    tee frozen-reference.sha256 | sha256sum --check --strict
sha256sum --check --strict upload.sha256
model=$(realpath -- "$(cat "$reference/model.path")")
(cd -- "$model" && sha256sum --check --strict --quiet "$reference/peer-support/model-controls.sha256")

stage=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$stage" >candidate.path
tar --no-same-owner --touch -xzf "$payload" -C "$stage"
(cd -- "$stage" && sha256sum --check --strict --quiet transfer-files.sha256)
cp -p -- "$reference/relocate_sglang_bounded_replay.py" "$reference/run_sglang_a3_tail_formal.sh" "$stage/"
cp -a -- "$reference/peer-support" "$reference/smoke-reference" "$stage/"
readiness="$stage/peer-support/recipe/check_ready.py"
benchmark="$stage/runtime/run_benchmark.py"
[[ -f "$readiness" && ! -L "$readiness" && -f "$benchmark" && ! -L "$benchmark" ]]
printf '%s\n' \
    "9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70  $readiness" \
    "958a1dd379bf2add29f0667ecfe5d788db680bb22b7f0665d7dfc0afd40d6933  $benchmark" |
    sha256sum --check --strict
python3 -B - "$readiness" "$benchmark" <<'PY'
from pathlib import Path
import sys

checks = (
    (Path(sys.argv[1]), '"chunked_prefill_size": 8192,'),
    (Path(sys.argv[2]), "cfg['chunked_prefill_size']==8192"),
)
for path, old in checks:
    code = path.read_text()
    new = old.replace("8192", "10240")
    assert code.count(old) == 1 and new not in code
    updated = code.replace(old, new)
    compile(updated, str(path), "exec")
    path.write_text(updated)
PY
sha256sum "$readiness" "$benchmark" >readiness.sha256
python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" >"$stage/relocation.json"
printf '%s\n' "$model" >"$stage/model.path"
python3 -B prepare_qli_40k.py "$stage/runtime" >qli-10240-source-sha256.json

# The measured recipe's input manifest covers host-only mHC build artifacts that
# the portable payload does not carry. Recover the exact files on this host.
mhc=runtime/compat/probe_g5/home/.cache/torch_extensions/py312_cpu/mhc_post
awk -v prefix="$mhc/" 'index($2,prefix)==1' "$reference/inputs.sha256" >mhc-host-seed.sha256
[[ $(wc -l <mhc-host-seed.sha256) == 5 ]]
(cd -- "$reference" && test ! -e "$mhc/lock" && sha256sum --check --strict --quiet "$job/mhc-host-seed.sha256")
while read -r _ rel; do
    [[ "$rel" == "$mhc/"* && "$rel" != *..* && -f "$reference/$rel" && ! -L "$reference/$rel" ]]
    mkdir -p -- "$stage/$mhc"
    cp -p -- "$reference/$rel" "$stage/$rel"
done <mhc-host-seed.sha256
(cd -- "$stage" && sha256sum --check --strict --quiet "$job/mhc-host-seed.sha256")
# Carry the already selected rotated implementation byte-for-byte from the local control.
for rel in runtime/compat/runtime/g33/engram_npu_uva.py runtime/compat/runtime/g31/engram_gate_a3.py; do
    cp -p -- "$reference/$rel" "$stage/$rel"
done
printf '%s
'     "6e1dd3b02ad3a340c2b1203e86ef7193c33816517076498d708616470fd94387  $stage/runtime/compat/runtime/g33/engram_npu_uva.py"     "546e9dac51436d31d47bdd459bc4cdd0c41dbc8e7c453e27fa3da57dcc684de5  $stage/runtime/compat/runtime/g31/engram_gate_a3.py" |
    sha256sum --check --strict
python3 -B - "$reference" "$stage" <<'PY' >launch-change.json
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys

reference, stage = map(Path, sys.argv[1:3])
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
assert argv.count("SGLANG_DSV41_ROUTED_MEGA_MOE=1") == 1
assert argv.count("SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY=1") == 1
assert argv[-1].count("--prefill-decode-interval 1") == 1
assert argv.count("SGLANG_NPU_FUSED_ROTATED_ENGRAM_GATE=1") == 1
target = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
index, = (i for i, item in enumerate(argv) if item.endswith(f":{target}:ro"))
mount = argv[index]
source = Path(mount[: -len(f":{target}:ro")])
adapter = stage / "external-inputs" / "wide-scoped-fuseep_dsv41.py"
subprocess.run([sys.executable, "-B", "prepare_scoped_fuseep_wide_prefill.py", str(source), str(adapter)], check=True)
argv[index] = f"{adapter}:{target}:ro"
old_chunk = "--chunked-prefill-size 32768"
assert argv[-1].count(old_chunk) == 1
argv[-1] = argv[-1].replace(old_chunk, "--chunked-prefill-size 40960")
qli_guard = "SGLANG_QLI_LOCAL_WARM_ROWS=10240"
assert qli_guard not in argv
entrypoint = argv.index("--entrypoint")
argv[entrypoint:entrypoint] = ["-e", qli_guard]
option = ["--chunked-prefill-size", 32768, 40960]
updated = (shlex.join(argv) + "\n").encode()
(stage / "launch.sh").write_bytes(updated)
review["formal_launch_sha256"] = sha256(updated).hexdigest()
(stage / "launch-review.json").write_text(json.dumps(review, indent=2) + "\n")
print(json.dumps({"baseline_sha256": sha256(old_launch).hexdigest(),
                  "combined_sha256": review["formal_launch_sha256"],
                  "launch_option": option, "qli_parity_rows": 10240}, indent=2))
PY
(
    cd -- "$stage"
    {
        awk '{print $2}' "$reference/inputs.sha256"
        printf '%s\n' peer-support/recipe/check_ready.py runtime/run_benchmark.py external-inputs/wide-scoped-fuseep_dsv41.py \
            runtime/combined_qli/qli_query_parallel.py runtime/combined_qli/qli_local_preparation.py \
            runtime/combined_qli/qli_warm_validation.py runtime/combined_qli/a3_source_components.py \
            runtime/compat/runtime/g33/engram_npu_uva.py runtime/compat/runtime/g31/engram_gate_a3.py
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
result=$(find "$stage/runtime/results/sglang" -name accepted_phases.json -printf '%h\n' -quit)
grep -qF 'TASK18_FUSEEP_WIDE_PREFILL ' "$stage/docker.log"
grep -qF V41_A3_FUSED_ROTATED_ENGRAM_EPILOGUE_ACTIVE "$stage/docker.log"
receipt="spare-$label-scoped-rotation-40960-qli10240-sqlite.json"
python3 -B "$job/export_sglang_receipt.py" "$result" --reference-tools "$stage/runtime" \
    --profiles "$profile" >"$receipt"
printf '%s-formal-and-quality-verified\n' "$label" >queue.phase
