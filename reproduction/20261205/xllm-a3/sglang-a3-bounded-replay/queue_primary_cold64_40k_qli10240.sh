#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
comparison_root=$(realpath -- "$2")
payload=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
profile=65536
expected_sqlite=d72f0703234af0c76640c2110b9899372ba93cf5e07105268671533d2255d1e2
expected_launch=fc381aea1b740e47819a33a37c620fefe05f18f561f79f1159081522ca6d62d0
expected_inputs=55b05ead4297e5f675c9362904744904ae9edbeb7cc8840ba5a97cc63ae864f2
run_phase=running-primary-cold64-scoped-megamoe-interval2-prefill40960
preceding=$(realpath -- "$6")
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
    "$expected_sqlite  $comparison_root/primary-cold64-scoped-megamoe-interval2-sqlite.json" \
    "$expected_launch  $reference/launch.sh" \
    "$expected_inputs  $reference/inputs.sha256" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $job/export_sglang_receipt.py" \
    "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057  $reference/fixed-answer-65536.json" \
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
        raise ValueError("The retained cold 64K inputs do not match the clean payload")
argv = [item.replace(str(reference), str(stage)).replace(before, after)
        for item in shlex.split(old_launch.decode())]
assert argv.count("SGLANG_DSV41_ROUTED_MEGA_MOE=1") == 1
assert argv.count("SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY=1") == 1
assert argv[-1].count("--prefill-decode-interval 2") == 1
assert "SGLANG_NPU_FUSED_ROTATED_ENGRAM_GATE=1" not in argv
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
            runtime/combined_qli/qli_warm_validation.py runtime/combined_qli/a3_source_components.py
    } | sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$stage/runtime" \
        --model-path "$model" --profiles "$profile" >"aisbench-$label-command-plan.json"
)
printf 'waiting-for-primary-deepinfer-cold128-terminal\n' >queue.phase
pid=$(cat "$preceding/pacing.pid")
deadline=$((SECONDS + 36000))
until [[ -s "$preceding/pacing.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/pacing.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$preceding/pacing.exit") == 0 ]] || exit 77
printf '%s\n' "$run_phase" >queue.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
    "$stage/peer-support/recipe" "" "$profile" >formal-controller.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp "$reference/fixed-answer-$profile.json" "$stage/fixed-answer-$profile.json"
result=$(find "$stage/runtime/results/sglang" -name accepted_phases.json -printf '%h\n' -quit)
grep -qF 'TASK18_FUSEEP_WIDE_PREFILL ' "$stage/docker.log"
receipt="primary-$label-scoped-interval2-40960-qli10240-sqlite.json"
python3 -B "$job/export_sglang_receipt.py" "$result" --reference-tools "$stage/runtime" \
    --profiles "$profile" >"$receipt"
printf '%s-formal-and-quality-verified\n' "$label" >queue.phase
