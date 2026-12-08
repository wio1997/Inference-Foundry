#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
comparison_root=$(realpath -- "$2")
payload=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
change=prefill-40960
profile=262144
expected_sqlite=0bef3a7677cdfd9f708466c425a1a1bbb0846bc83696a7d212cf1a86a23bf0e0
expected_launch=633400f9520fc6fefb725f6e96acaad1eaa057bd7d1b429ee07459a473655b85
expected_inputs=eece2930cec5ea94532babd5e71c9e8f3597c2b2feb0543e8f1ccb26c7cd2781
run_phase=running-primary-cold256-rotated-engram-prefill40960-qli10240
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
    "$expected_sqlite  $comparison_root/primary-cold256-rotated-engram-sqlite.json" \
    "$expected_launch  $reference/launch.sh" \
    "$expected_inputs  $reference/inputs.sha256" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $job/export_sglang_receipt.py" \
    "60233db9d2726a53717d5a802aadd25d2596a8a5e45557cfc4cb94838a0eaf96  $reference/fixed-answer-262144.json" \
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
if [[ "$change" == prefill-40960 ]]; then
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
fi
python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" >"$stage/relocation.json"
printf '%s\n' "$model" >"$stage/model.path"
if [[ "$change" == prefill-40960 ]]; then
    frozen_adapter="$stage/external-inputs/0-fuseep_dsv41.py"
    candidate_adapter="$stage/external-inputs/fuseep_dsv41_40k_candidate.py"
    [[ -f "$frozen_adapter" && ! -L "$frozen_adapter" ]]
    python3 -B prepare_fuseep_wide_prefill.py "$frozen_adapter" "$candidate_adapter"
    mv -f -- "$candidate_adapter" "$frozen_adapter"
    sha256sum "$frozen_adapter" >fuseep-candidate.sha256
    python3 -B prepare_qli_40k.py "$stage/runtime" >qli-10240-source-sha256.json
fi

provider="$stage/runtime/compat/runtime"
python3 -B prepare_sglang_rotated_engram_fusion.py "$provider/g33/engram_npu_uva.py" \
    "$provider/g31/engram_gate_a3.py" gate-candidate --epilogue-only >gate-candidate.json
printf '%s\n' \
    '6e1dd3b02ad3a340c2b1203e86ef7193c33816517076498d708616470fd94387  gate-candidate/engram_npu_uva.py' \
    '546e9dac51436d31d47bdd459bc4cdd0c41dbc8e7c453e27fa3da57dcc684de5  gate-candidate/engram_gate_a3.py' |
    sha256sum --check --strict
cp -- gate-candidate/engram_npu_uva.py "$provider/g33/engram_npu_uva.py"
cp -- gate-candidate/engram_gate_a3.py "$provider/g31/engram_gate_a3.py"

python3 -B - "$reference" "$stage" "$change" <<'PY' >launch-change.json
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

reference, stage = map(Path, sys.argv[1:3])
change = sys.argv[3]
flag = "SGLANG_NPU_FUSED_ROTATED_ENGRAM_GATE"
before = (reference / "name").read_text().strip()
after = (stage / "name").read_text().strip()
old_launch = (reference / "launch.sh").read_bytes()
review = json.loads((stage / "launch-review.json").read_bytes())
old_review = json.loads((reference / "launch-review.json").read_bytes())
for key in ("baseline_launch_sha256", "input_manifest_sha256", "measured_source_manifest_sha256"):
    if review[key] != old_review[key]:
        raise ValueError("The retained cold 256K inputs do not match the clean payload")
argv = [item.replace(str(reference), str(stage)).replace(before, after)
        for item in shlex.split(old_launch.decode())]
if change == "rotated-engram":
    assert not any(item.startswith(flag + "=") for item in argv)
    index = argv.index("--entrypoint")
    argv[index:index] = ["-e", f"{flag}=1"]
    option = [flag, 1]
else:
    assert argv.count(f"{flag}=1") == 1
    previous = "--chunked-prefill-size 32768"
    assert argv[-1].count(previous) == 1
    argv[-1] = argv[-1].replace(previous, "--chunked-prefill-size 40960")
    option = ["--chunked-prefill-size", 32768, 40960]
    qli_guard = "SGLANG_QLI_LOCAL_WARM_ROWS=10240"
    assert qli_guard not in argv
    index = argv.index("--entrypoint")
    argv[index:index] = ["-e", qli_guard]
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
        printf '%s\n' runtime/compat/runtime/g33/engram_npu_uva.py runtime/compat/runtime/g31/engram_gate_a3.py
        if [[ "$change" == prefill-40960 ]]; then
            printf '%s\n' peer-support/recipe/check_ready.py runtime/run_benchmark.py external-inputs/0-fuseep_dsv41.py \
                runtime/combined_qli/qli_query_parallel.py runtime/combined_qli/qli_local_preparation.py \
                runtime/combined_qli/qli_warm_validation.py runtime/combined_qli/a3_source_components.py
        fi
    } | sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$stage/runtime" \
        --model-path "$model" --profiles "$profile" >"aisbench-$label-command-plan.json"
)
if [[ "$change" == prefill-40960 ]]; then
    printf 'waiting-for-primary-cold64-interval2-terminal\n' >queue.phase
    pid=$(cat "$preceding/queue.pid")
    deadline=$((SECONDS + 18000))
    until [[ -s "$preceding/queue.exit" ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/queue.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 20
    done
    [[ $(cat "$preceding/queue.exit") == 0 ]] || exit 77
fi
printf '%s\n' "$run_phase" >queue.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
    "$stage/peer-support/recipe" "" "$profile" >formal-controller.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp "$reference/fixed-answer-$profile.json" "$stage/fixed-answer-$profile.json"
grep -qF 'V41_A3_FUSED_ROTATED_ENGRAM_EPILOGUE_ACTIVE' "$stage/docker.log"
result=$(find "$stage/runtime/results/sglang" -name accepted_phases.json -printf '%h\n' -quit)
receipt="combined-$label-sqlite.json"
if [[ "$change" == prefill-40960 ]]; then
    grep -qF 'TASK18_FUSEEP_WIDE_PREFILL ' "$stage/docker.log"
    receipt="primary-$label-prefill40960-wide-qli10240-sqlite.json"
fi
python3 -B "$job/export_sglang_receipt.py" "$result" --reference-tools "$stage/runtime" \
    --profiles "$profile" >"$receipt"
printf '%s-formal-and-quality-verified\n' "$label" >queue.phase
