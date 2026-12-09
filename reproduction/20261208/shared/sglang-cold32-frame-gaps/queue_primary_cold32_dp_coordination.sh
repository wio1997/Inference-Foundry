#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
preceding=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
cd -- "$job"
exec {guard}>queue.lock
flock -n "$guard"
inspection_container=
finish() {
    local status=$?
    if [[ -n "$inspection_container" ]]; then
        docker rm "$inspection_container" >/dev/null || true
    fi
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$reference/formal.exit") == 0 ]]
sha256sum --check --strict upload.sha256
printf '%s\n' \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $reference/payload.tar.gz" \
    "fe47b2da8250fd224fd789395f81dc5fe6934afba3135cd87e5dfac69ed5c732  $reference/relocate_sglang_bounded_replay.py" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "5c39b1ecd845887074651b9b096aa03aacf52cf30a67efc93683b86927dd2494  $reference/inputs.sha256" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $reference/independent-sqlite.R5CPCz/export_sglang_receipt.py" |
    sha256sum --check --strict
model=$(realpath -e -- "$(cat "$reference/model.path")")
(cd -- "$model" && sha256sum --check --strict --quiet "$reference/peer-support/model-controls.sha256")

printf 'staging-cold32-dp-coordination\n' >queue.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
tar --no-same-owner --touch -xzf "$reference/payload.tar.gz" -C "$candidate"
(cd -- "$candidate" && sha256sum --check --strict --quiet transfer-files.sha256)
cp -p -- "$reference/relocate_sglang_bounded_replay.py" "$reference/run_sglang_a3_tail_formal.sh" "$candidate/"
cp -a -- "$reference/peer-support" "$reference/smoke-reference" "$candidate/"
python3 -B "$candidate/relocate_sglang_bounded_replay.py" rebind "$candidate" >"$candidate/relocation.json"
printf '%s\n' "$model" >"$candidate/model.path"

layer_root=/sgl-workspace/sglang/python/sglang/srt/layers
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
mkdir -- "$candidate/dp-coordination"
cp -- "$candidate/runtime/compat/runtime/g31/engram.py" "$candidate/dp-coordination/engram.py"
inspection_container=$(docker create --label task=TASK-18 "$image" /bin/true)
docker cp "$inspection_container:$layer_root/attention/dsv4/dsv41_sparse.py" "$candidate/dp-coordination/dsv41_sparse.py"
docker rm "$inspection_container" >/dev/null
inspection_container=
(
    cd -- "$candidate/dp-coordination"
    sha256sum engram.py dsv41_sparse.py >"$job/original-overlay.sha256"
    patch --batch --forward --fuzz=0 --no-backup-if-mismatch -p1 <"$job/sglang-engram-coordinated-verify-padding.patch"
    patch --batch --forward --fuzz=0 --no-backup-if-mismatch -p1 <"$job/sglang-dsv41-sparse-coordinated-padding.patch"
    sha256sum engram.py dsv41_sparse.py >"$job/candidate-overlay.sha256"
)
python3 -B - "$candidate" "$layer_root" "$image" <<'PY'
import ast
from pathlib import Path
import shlex
import sys

stage, layer_root, image = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
launcher = stage / "launch.sh"
original = launcher.read_text()
argv = shlex.split(original)
if argv[:2] != ["docker", "run"] or argv.count(image) != 1:
    raise ValueError("Unexpected Docker launcher")
engine_command = argv[-1]
for expected in ("--chunked-prefill-size 32768", "--prefill-decode-interval 1", "--speculative-num-draft-tokens 5"):
    if expected not in engine_command:
        raise ValueError(f"Unexpected serving configuration: {expected}")
coordination_key = "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION="
if any(coordination_key in item for item in argv):
    raise ValueError("Coordination already set in the reference launcher")
engram_mount = f"{stage}/runtime/compat/runtime/g31/engram.py:{layer_root}/engram.py:ro"
sparse_target = f"{layer_root}/attention/dsv4/dsv41_sparse.py"
if argv.count(engram_mount) != 1 or any(f":{sparse_target}:" in item for item in argv):
    raise ValueError("Unexpected existing mounts")
for name in ("engram.py", "dsv41_sparse.py"):
    ast.parse((stage / "dp-coordination" / name).read_text())
argv[argv.index(engram_mount)] = f"{stage}/dp-coordination/engram.py:{layer_root}/engram.py:ro"
index = argv.index(image)
argv[index:index] = ["-e", coordination_key + "1", "-v",
                     f"{stage}/dp-coordination/dsv41_sparse.py:{sparse_target}:ro"]
(stage / "launch-before-coordinate.sh").write_text(original)
launcher.write_text(shlex.join(argv) + "\n")
PY
(
    cd -- "$candidate"
    { awk '{print $2}' "$reference/inputs.sha256"; printf '%s\n' dp-coordination/engram.py dp-coordination/dsv41_sparse.py; } |
        sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$candidate/runtime" \
        --model-path "$model" --profiles 32768 >aisbench-short-command-plan.json
)
sha256sum "$candidate/launch.sh" >candidate-launch.sha256
printf 'waiting-for-xllm-pair-terminal\n' >queue.phase
pid=$(cat "$preceding/pair.pid")
deadline=$((SECONDS+5400))
until [[ -s "$preceding/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/pair.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/pair.exit") == 0 ]] || exit 77
printf 'running-cold32-dp-coordination\n' >queue.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$candidate/smoke-reference" "$pool" "$legacy" \
    "$candidate/peer-support/recipe" "" 32768 >formal-controller.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-32768.json" "$candidate/fixed-answer-32768.json"
report=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
python3 -B "$reference/independent-sqlite.R5CPCz/export_sglang_receipt.py" "$report" \
    --reference-tools "$candidate/runtime" --profiles 32768 >primary-cold32-dp-coordination-sqlite.json
printf 'cold32-dp-coordination-formal-and-quality-verified\n' >queue.phase
