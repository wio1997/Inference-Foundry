#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
reference=$(realpath -- "$2")
preceding=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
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
python3 -B bind_target_verify_graph_pair.py stage "$control" "$candidate" "$job/graph-overlay" >launch-contrast.json
(
    cd -- "$candidate"
    awk '{print $2}' "$reference/inputs.sha256" | sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$candidate/runtime" \
        --model-path "$model" --profiles 32768 65536 >aisbench-short-command-plan.json
)
printf 'waiting-for-primary-cold128-terminal\n' >queue.phase
pid=$(cat "$preceding/queue.pid")
deadline=$((SECONDS+18000))
until [[ -s "$preceding/queue.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/queue.exit" ]] || exit 76
    ((SECONDS<deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/queue.exit") == 0 ]] || exit 77

python3 -B bind_target_verify_graph_pair.py verify "$control" "$candidate" "$job/graph-overlay" >launch-contrast-live.json
printf 'running-primary-cold32-cold64-scoped-megamoe\n' >queue.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$candidate/smoke-reference" "$pool" "$legacy" \
    "$candidate/peer-support/recipe" "" 32768 65536 >formal-controller.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
for profile in 32768 65536; do
    cmp -- "$reference/fixed-answer-$profile.json" "$candidate/fixed-answer-$profile.json"
done
report=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
python3 -B "$reference/independent-sqlite.R5CPCz/export_sglang_receipt.py" "$report" \
    --reference-tools "$candidate/runtime" --profiles 32768 65536 >primary-cold32-cold64-scoped-megamoe-sqlite.json
printf 'primary-cold32-cold64-formal-and-quality-verified\n' >queue.phase
