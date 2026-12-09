#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
preceding=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
exporter=$(realpath -e -- "$6")
cd -- "$job"
exec {lock}>run.lock
flock -n "$lock"
[[ ! -e run.exit && $(cat prepare.exit) == 0 && $(cat "$reference/formal.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >run.exit.next
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM

stage=$(realpath -e -- "$(cat candidate.path)")
[[ "$stage" == "$job/candidate."* && ! -e "$stage/formal.exit" ]]
printf '%s\n' \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $exporter" |
    sha256sum --check --strict
(cd -- "$stage" && sha256sum --check --quiet --strict prepared-launch.sha256)

printf 'waiting-for-cold32-fuseep-split-pair\n' >run.phase
pid=$(cat "$preceding/pair.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/pair.exit") == 0 ]] || exit 77

(cd -- "$stage" && sha256sum --check --quiet --strict inputs.sha256)
printf 'running-primary-cold128-scoped-megamoe-rotated-engram-owner-counts\n' >run.phase
bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
    "$stage/peer-support/recipe" "" 131072 >formal.log 2>&1
[[ $(cat "$stage/formal.exit") == 0 ]]
cmp -- "$reference/fixed-answer-131072.json" "$stage/fixed-answer-131072.json"
report=$(find "$stage/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
python3 -B "$exporter" "$report" --reference-tools "$stage/runtime" --profiles 131072 \
    >primary-cold128-scoped-rotated-owner-count-sqlite.json
printf 'primary-cold128-scoped-megamoe-rotated-engram-owner-counts-qualified\n' >run.phase
