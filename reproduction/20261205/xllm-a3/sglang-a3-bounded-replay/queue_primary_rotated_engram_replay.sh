#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
reference=$(realpath -- "$2")
preceding=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
predecessor_kind=${6:-pacing}
case "$predecessor_kind" in
    pacing|pair|candidate) ;;
    *) exit 64 ;;
esac
profile=${7:-262144}
case "$profile" in
    32768|65536|131072|262144) ;;
    *) exit 64 ;;
esac
label="cold$((profile / 1024))"
cd -- "$stage"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$reference/formal.exit") == 0 ]]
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

candidate=$(mktemp -d "$stage/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
tar --no-same-owner --touch -xzf "$reference/payload.tar.gz" -C "$candidate"
(cd -- "$candidate" && sha256sum --check --strict --quiet transfer-files.sha256)
cp -p -- "$reference/relocate_sglang_bounded_replay.py" "$reference/run_sglang_a3_tail_formal.sh" "$candidate/"
cp -a -- "$reference/peer-support" "$reference/smoke-reference" "$candidate/"
python3 -B "$candidate/relocate_sglang_bounded_replay.py" rebind "$candidate" >"$candidate/relocation.json"
printf '%s\n' "$model" >"$candidate/model.path"
runtime="$candidate/runtime/compat/runtime"
python3 -B "$stage/prepare_sglang_rotated_engram_fusion.py" \
    "$runtime/g33/engram_npu_uva.py" "$runtime/g31/engram_gate_a3.py" "$stage/gate-candidate" \
    --epilogue-only >candidate-provider.json
printf '%s\n' \
    '6e1dd3b02ad3a340c2b1203e86ef7193c33816517076498d708616470fd94387  gate-candidate/engram_npu_uva.py' \
    '546e9dac51436d31d47bdd459bc4cdd0c41dbc8e7c453e27fa3da57dcc684de5  gate-candidate/engram_gate_a3.py' |
    sha256sum --check --strict
cp -- gate-candidate/engram_npu_uva.py "$runtime/g33/engram_npu_uva.py"
cp -- gate-candidate/engram_gate_a3.py "$runtime/g31/engram_gate_a3.py"

python3 -B - "$reference" "$candidate" <<'PY' >launch-change.json
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

reference, candidate = map(Path, sys.argv[1:])
flag = "SGLANG_NPU_FUSED_ROTATED_ENGRAM_GATE"
metadata = []
normalized = []
for path in (reference, candidate):
    raw = (path / "launch.sh").read_bytes()
    review = json.loads((path / "launch-review.json").read_bytes())
    if sha256(raw).hexdigest() != review["formal_launch_sha256"]:
        raise ValueError("Launch does not match the validated original")
    argv = shlex.split(raw.decode())
    if any(arg.startswith(f"{flag}=") for arg in argv):
        raise ValueError("Unexpected rotated Engram environment override")
    if path == candidate:
        index = argv.index("--entrypoint")
        argv[index:index] = ["-e", f"{flag}=1"]
        raw = (shlex.join(argv) + "\n").encode()
        (path / "launch.sh").write_bytes(raw)
        review["formal_launch_sha256"] = sha256(raw).hexdigest()
        (path / "launch-review.json").write_text(json.dumps(review, indent=2) + "\n")
        del argv[index:index+2]
    runtime_name = (path / "name").read_text().strip()
    normalized.append([arg.replace(str(path), "<stage>").replace(runtime_name, "<container>") for arg in argv])
    metadata.append(review)
if normalized[0] != normalized[1]:
    raise ValueError("Another launch setting differs")
for key in ("baseline_launch_sha256", "input_manifest_sha256", "measured_source_manifest_sha256"):
    if metadata[0][key] != metadata[1][key]:
        raise ValueError("The original benchmark used different inputs")
print(json.dumps({"only_launch_change": [flag, 1],
                  "reference_launcher_sha256": metadata[0]["formal_launch_sha256"],
                  "candidate_launcher_sha256": metadata[1]["formal_launch_sha256"]}, indent=2))
PY
(
    cd -- "$candidate"
    {
        awk '{print $2}' "$reference/inputs.sha256"
        printf '%s\n' runtime/compat/runtime/g33/engram_npu_uva.py runtime/compat/runtime/g31/engram_gate_a3.py
    } | sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$candidate/runtime" \
        --model-path "$model" --profiles "$profile" >"aisbench-$label-command-plan.json"
)

printf 'waiting-for-%s-terminal\n' "$predecessor_kind" >queue.phase
pid=$(cat "$preceding/$predecessor_kind.pid")
predecessor_exit="$preceding/$predecessor_kind.exit"
deadline=$((SECONDS + 18000))
until [[ -s "$predecessor_exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor_exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$predecessor_exit") == 0 ]] || exit 77

printf 'running-primary-%s-rotated-engram\n' "$label" >queue.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$candidate/smoke-reference" "$pool" "$legacy" \
    "$candidate/peer-support/recipe" "" "$profile" >formal-controller.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-$profile.json" "$candidate/fixed-answer-$profile.json"
report=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
receipt="primary-$label-rotated-engram-sqlite.json"
python3 -B "$reference/independent-sqlite.R5CPCz/export_sglang_receipt.py" "$report" \
    --reference-tools "$candidate/runtime" --profiles "$profile" >"$receipt.next"
grep -qF 'V41_A3_FUSED_ROTATED_ENGRAM_EPILOGUE_ACTIVE' "$candidate/docker.log"
mv -f -- "$receipt.next" "$receipt"
printf 'primary-%s-formal-and-quality-verified\n' "$label" >queue.phase
