#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
comparison_root=$(realpath -- "$2")
payload=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
change=${6:-rotated-engram}
case "$change" in
    rotated-engram)
        profile=65536
        expected_sqlite=917fd50bbba7baef3397ad2f0b46452fa2791d28ed228aa0c55f6acea207e397
        expected_launch=bbd5b1ad9566db198269004207965138d20cbf9ab60c9445a8588fde5da0699d
        expected_inputs=fcb1ae231af570f0e48e00f5d8524534a2fb9b325071f5f46ca6abc71ad7ae75
        run_phase=running-cold64-rotated-engram-scoped-megamoe
        ;;
    prefill-40960)
        profile=262144
        expected_sqlite=49e232e82233d2f633bcda9e1265b65dc17c585e495ad14d3d452f69ac9ba41b
        expected_launch=087911da4aba253c21a960be570ebadcdb682397efb16d2d6832cd9f304f14de
        expected_inputs=e6b9386f0ca8c7fd34ea23db114733d6ed40c98781181e60cc5f63220bb127a1
        run_phase=running-cold256-rotated-engram-prefill40960-qli10240
        preceding=$(realpath -- "${7:?The successful same-host operator probe is required}")
        ;;
    *) exit 64 ;;
esac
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
if [[ "$change" == rotated-engram ]]; then
    python3 -B "$comparison_root/bind_target_verify_graph_pair.py" verify \
        "$control" "$reference" "$comparison_root/graph-overlay" >megamoe-verified.json
else
    python3 -B "$comparison_root/bind_rotated_engram_gate_pair.py" verify \
        "$control" "$reference" "$comparison_root/gate-input.json" >rotated-provider-verified.json
fi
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
python3 -B "$stage/relocate_sglang_bounded_replay.py" rebind "$stage" \
    --model-root "$model" --model-controls "$reference/peer-support/model-controls.sha256" >"$stage/relocation.json"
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
        raise ValueError("The retained cold 64K inputs do not match the clean payload")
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
                  "only_new_option": option}, indent=2))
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
    printf 'waiting-for-wide-fuseep-device-probe-terminal\n' >queue.phase
    pid=$(cat "$preceding/probe.pid")
    deadline=$((SECONDS + 7200))
    until [[ -s "$preceding/probe.exit" ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/probe.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 20
    done
    python3 -B - "$preceding/probe-result-audit.json" <<'PYDEVICE'
import json
from pathlib import Path
import sys

probe = json.loads(Path(sys.argv[1]).read_bytes())
assert probe["device_quiescent"]
assert probe["comparison"] == "2560 rows versus 2048+512 on the pinned FuseEP provider"
ranks = probe["ranks"]
assert [r["rank"] for r in ranks] == list(range(16))
assert [r["source_rows"] for r in ranks] == [2560] * 4 + [0] * 12
assert all(r["equal_bf16"] and r["local_expert_counts_exact"] and r["max_abs"] == 0
           for r in ranks)
PYDEVICE
    [[ -z $(docker ps -aq --filter "id=$(cat "$preceding/container.id")") ]]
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
    receipt="$label-prefill40960-wide-qli10240-sqlite.json"
fi
python3 -B "$comparison_root/export_sglang_receipt.py" "$result" --reference-tools "$stage/runtime" \
    --profiles "$profile" >"$receipt"
printf '%s-formal-and-quality-verified\n' "$label" >queue.phase
