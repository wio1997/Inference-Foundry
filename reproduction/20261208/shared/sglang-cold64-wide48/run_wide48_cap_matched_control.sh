#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -e "$1")
wide_root=$(realpath -e "$2")
wide_pid="$3"
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
tools=$(realpath -e "$6")
audit=$(realpath -e "$7")
cd "$root"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -e pair.exit && ! -e matched-audit.exit && -s fresh-wide48-pair.json ]]

finish() {
    local status=$?
    if [[ ! -f pair.exit ]]; then
        printf '%s\n' "$status" >pair.exit.next
        mv -- pair.exit.next pair.exit
    fi
    printf '%s\n' "$status" >matched-audit.exit.next
    mv -- matched-audit.exit.next matched-audit.exit
}
trap finish EXIT
trap 'exit 143' TERM

field() {
    python3 -B -c 'import json,sys; print(json.load(open("fresh-wide48-pair.json"))[sys.argv[1]])' "$1"
}
[[ $(realpath -e "$(field wide_parent)") == "$wide_root" ]]
wide=$(realpath -e "$(field wide_stage)")
narrow=$(realpath -e "$(field narrow_stage)")
[[ "$wide" == "$wide_root/"* && "$narrow" == "$root/"* ]]
[[ $(sha256sum "$narrow/launch.sh" | cut -d' ' -f1) == "$(field narrow_launch_sha256)" ]]
[[ $(sha256sum "$wide/launch.sh" | cut -d' ' -f1) == "$(field wide_launch_sha256)" ]]
printf 'waiting-wide-formal\n' >pair.phase
deadline=$((SECONDS + 7200))
until [[ -s "$wide_root/pair.exit" ]]; do
    if ! kill -0 "$wide_pid" 2>/dev/null && [[ ! -s "$wide_root/pair.exit" ]]; then
        exit 76
    fi
    (( SECONDS < deadline )) || exit 75
    sleep 25
done
if [[ $(cat "$wide_root/pair.exit") != 0 || $(cat "$wide/formal.exit") != 0 ]]; then
    printf 'wide-formal-ineligible\n' >pair.phase
    exit 65
fi
accepted=("$wide"/runtime/results/sglang/*/accepted_phases.json)
[[ ${#accepted[@]} == 1 && -s "${accepted[0]}" && -s "$wide/fixed-answer-65536.json" ]]
printf 'narrow\n' >pair.phase
parent=$(dirname "$narrow")
bash "$narrow/run_sglang_a3_tail_formal.sh" "$narrow" "$parent/smoke-reference" \
    "$pool" "$legacy" "$parent/readiness-recipe" "" 65536 >"$narrow/pair-controller.log" 2>&1
[[ $(cat "$narrow/formal.exit") == 0 ]]
printf '0\n' >pair.exit.next
mv -- pair.exit.next pair.exit
printf 'auditing\n' >pair.phase
python3 -B "$audit" "$root" "$tools" >cap-matched-comparison.json.next
mv -- cap-matched-comparison.json.next cap-matched-comparison.json
printf 'complete\n' >pair.phase
