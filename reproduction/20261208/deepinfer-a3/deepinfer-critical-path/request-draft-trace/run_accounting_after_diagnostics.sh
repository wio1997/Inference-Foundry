#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
diagnostic=$(realpath -e -- "$2")
stream_tools=$(realpath -e -- "$3")
timeline=$(realpath -e -- "$4")
repeat_tools=$(realpath -e -- "$5")
cd -- "$job"
exec {lock}>accounting.lock
flock -n "$lock"
[[ ! -e accounting.exit ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >accounting.exit.next
    mv -f -- accounting.exit.next accounting.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-deepinfer-cold32-request-drafts\n' >accounting.phase
pid=$(cat "$diagnostic/pair.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$diagnostic/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$diagnostic/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$diagnostic/pair.exit") == 0 ]] || exit 77

selected=$(realpath -e -- "$(cat "$diagnostic/selected/active-run.path")")
alternative=$(realpath -e -- "$(cat "$diagnostic/vote-off/active-run.path")")
[[ "$selected" != "$alternative" ]]
printf 'matching-frozen-requests-and-draft-counters\n' >accounting.phase
python3 -B compare_request_draft_pair.py "$selected" "$diagnostic/selected-draft-counters.json" \
    "$alternative" "$diagnostic/vote-off-draft-counters.json" "$stream_tools" "$timeline" "$repeat_tools" \
    --profile 32768 >cold32-paired-request-counters.json.next
mv -f -- cold32-paired-request-counters.json.next cold32-paired-request-counters.json
printf 'cold32-request-draft-accounting-complete\n' >accounting.phase
