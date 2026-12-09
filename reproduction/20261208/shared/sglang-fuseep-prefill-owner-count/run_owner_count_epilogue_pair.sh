#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
preceding=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
exporter=$(realpath -e -- "$6")
profile=${7:-32768}
predecessor_kind=${8:-run}
[[ "$profile" == 32768 || "$profile" == 65536 ]]
[[ "$predecessor_kind" == run || "$predecessor_kind" == pair ]]
cd -- "$job"
exec {lock}>pair.lock
flock -n "$lock"
[[ ! -e pair.exit && $(cat prepare.exit) == 0 && $(cat "$reference/formal.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf '%s\n' \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $exporter" |
    sha256sum --check --strict
printf 'waiting-for-preceding-%s\n' "$predecessor_kind" >pair.phase
pid=$(cat "$preceding/$predecessor_kind.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/$predecessor_kind.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/$predecessor_kind.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/$predecessor_kind.exit") == 0 ]] || exit 77

for split in 22 5; do
    stage=$(realpath -e -- "$(cat "candidate-split-$split.path")")
    [[ "$stage" == "$job/candidate-split-$split."* && ! -e "$stage/formal.exit" ]]
    (cd -- "$stage" && sha256sum --check --quiet --strict prepared-launch.sha256)
    printf 'running-primary-cold%s-owner-counts-split-%s\n' "$((profile / 1024))" "$split" >pair.phase
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
        "$stage/peer-support/recipe" "" "$profile" >"formal-split-$split.log" 2>&1
    [[ $(cat "$stage/formal.exit") == 0 ]]
    cmp -- "$reference/fixed-answer-$profile.json" "$stage/fixed-answer-$profile.json"
    report=$(find "$stage/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
    python3 -B "$exporter" "$report" --reference-tools "$stage/runtime" --profiles "$profile" \
        >"primary-cold$((profile / 1024))-split-$split-sqlite.json"
done
printf 'primary-cold%s-owner-counts-epilogue-split-pair-qualified\n' "$((profile / 1024))" >pair.phase
