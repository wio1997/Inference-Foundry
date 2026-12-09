#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
diagnostic=$(realpath -e -- "$2")
tokenizer=$(realpath -e -- "$3")
stream_tools=$(realpath -e -- "$4")
timeline=$(realpath -e -- "$5")
repeat_tools=$(realpath -e -- "$6")
cd -- "$job"
exec {guard}>prefix-accounting.lock
flock -n "$guard"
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
[[ $(cat "$diagnostic/pair.exit") == 0 ]]

printf '%s\n' "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b  $tokenizer" | sha256sum -c --strict
printf 'matching-exact-input-token-prefixes\n' >accounting.phase
for mode in selected vote-off; do
    run=$(realpath -e -- "$(cat "$diagnostic/$mode/active-run.path")")
    if [[ ! -s "$mode-prefix-map.json" ]]; then
        timeout 60 docker run --rm --runtime runc --network none --cpus 1 --memory 1g --read-only \
            --label task=TASK-18 -e TOKENIZERS_PARALLELISM=false -e PYTHONDONTWRITEBYTECODE=1 \
            -v "$job:/tools:ro" -v "$run/aisbench:/evidence:ro" -v "$diagnostic:/traces:ro" \
            -v "$tokenizer:/model/tokenizer.json:ro" --entrypoint python3 \
            sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76 \
            -B /tools/map_draft_prompt_prefixes.py /evidence/formal_32768_validated.json \
            "/traces/$mode-draft-counters.json" /model/tokenizer.json >"$mode-prefix-map.json.next"
        mv -f -- "$mode-prefix-map.json.next" "$mode-prefix-map.json"
    fi
done
selected=$(realpath -e -- "$(cat "$diagnostic/selected/active-run.path")")
alternative=$(realpath -e -- "$(cat "$diagnostic/vote-off/active-run.path")")
[[ "$selected" != "$alternative" ]]
python3 -B compare_request_draft_pair.py "$selected" "$diagnostic/selected-draft-counters.json" \
    "$alternative" "$diagnostic/vote-off-draft-counters.json" "$stream_tools" "$timeline" "$repeat_tools" \
    --profile 32768 --a-prefix-map selected-prefix-map.json --b-prefix-map vote-off-prefix-map.json \
    >cold32-paired-request-counters.json.next
mv -f -- cold32-paired-request-counters.json.next cold32-paired-request-counters.json
printf 'cold32-request-draft-prefix-accounting-complete\n' >accounting.phase
