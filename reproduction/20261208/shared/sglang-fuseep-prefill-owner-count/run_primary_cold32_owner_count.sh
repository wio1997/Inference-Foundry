#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
ep16=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
cd -- "$job"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$reference/formal.exit") == 0 && $(cat "$ep16/queue.exit") == 0 ]]
test -s "$ep16/owner-count-ep16-summary.json"
sha256sum --check --strict upload.sha256
printf '%s\n' \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $reference/payload.tar.gz" \
    "fe47b2da8250fd224fd789395f81dc5fe6934afba3135cd87e5dfac69ed5c732  $reference/relocate_sglang_bounded_replay.py" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $reference/run_sglang_a3_tail_formal.sh" \
    "5c39b1ecd845887074651b9b096aa03aacf52cf30a67efc93683b86927dd2494  $reference/inputs.sha256" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $reference/independent-sqlite.R5CPCz/export_sglang_receipt.py" |
    sha256sum --check --strict
(cd -- "$ep16" && sha256sum --check --quiet --strict fixture.sha256)
model=$(realpath -e -- "$(cat "$reference/model.path")")
(cd -- "$model" && sha256sum --check --strict --quiet "$reference/peer-support/model-controls.sha256")

printf 'staging-cold32-fuseep-owner-counts\n' >queue.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
tar --no-same-owner --touch -xzf "$reference/payload.tar.gz" -C "$candidate"
(cd -- "$candidate" && sha256sum --check --strict --quiet transfer-files.sha256)
cp -p -- "$reference/relocate_sglang_bounded_replay.py" "$reference/run_sglang_a3_tail_formal.sh" "$candidate/"
cp -a -- "$reference/peer-support" "$reference/smoke-reference" "$candidate/"
python3 -B "$candidate/relocate_sglang_bounded_replay.py" rebind "$candidate" >"$candidate/relocation.json"
printf '%s\n' "$model" >"$candidate/model.path"
mkdir -- "$candidate/owner-count-overlay"
cp -p -- "$ep16/fuseep_dsv41.py" "$ep16/fuseep_owner_counts.py" "$candidate/owner-count-overlay/"
python3 -B bind_cold32_owner_count.py "$candidate" >candidate-launch.json
(
    cd -- "$candidate"
    { awk '{print $2}' "$reference/inputs.sha256"; printf '%s\n' owner-count-overlay/fuseep_dsv41.py owner-count-overlay/fuseep_owner_counts.py; } |
        sort -u | xargs sha256sum >inputs.sha256
    bash -n launch.sh
    python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$candidate/runtime" \
        --model-path "$model" --profiles 32768 >aisbench-short-command-plan.json
)
printf 'running-primary-cold32-fuseep-owner-counts\n' >queue.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$candidate/smoke-reference" "$pool" "$legacy" \
    "$candidate/peer-support/recipe" "" 32768 >formal-controller.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-32768.json" "$candidate/fixed-answer-32768.json"
report=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
python3 -B "$reference/independent-sqlite.R5CPCz/export_sglang_receipt.py" "$report" \
    --reference-tools "$candidate/runtime" --profiles 32768 >primary-cold32-owner-count-sqlite.json
printf 'cold32-fuseep-owner-counts-formal-and-quality-verified\n' >queue.phase
