#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
previous=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
tail_args=()
arms=(global scoped)
prior_formal=
prior_formal_exit=trial.exit
prior_formal_pid=trial.pid
case "${7:-}" in
    "") ;;
    --native-tail) tail_args=(--native-tail) ;;
    --native-prefill-kv-trace)
        tail_args=(--native-tail --prefill-kv-source "$(realpath -e "$8")")
        ;;
    --native-first-draft-trace)
        tail_args=(--native-tail --first-draft-source "$(realpath -e "$8")")
        if [[ -n "${9:-}" ]]; then prior_formal=$(realpath -e "$9"); fi
        ;;
    --native-draft-stage-trace)
        tail_args=(--native-tail --first-draft-source "$(realpath -e "$8")"
                   --draft-stage-source "$(realpath -e "$9")")
        prior_formal=$(realpath -e "${10}")
        prior_formal_exit=queue.exit
        prior_formal_pid=queue.pid
        ;;
    --native-draft-attention-trace)
        tail_args=(--native-tail --first-draft-source "$(realpath -e "$8")"
                   --draft-stage-source "$(realpath -e "$9")"
                   --draft-attention-linear-source "$(realpath -e "${10}")")
        ;;
    --resume-native-scoped)
        tail_args=(--native-tail)
        arms=(scoped)
        ;;
    *) exit 64 ;;
esac
cd "$job"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -e pair.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS
if [[ -n "$prior_formal" ]]; then
    printf 'waiting-for-prior-formal-release\n' >pair.phase
    pid=$(cat "$prior_formal/$prior_formal_pid")
    deadline=$((SECONDS + 3600))
    until [[ -s "$prior_formal/$prior_formal_exit" ]]; do
        ps -p "$pid" -o args= | grep -Fq "$prior_formal/" || [[ -s "$prior_formal/$prior_formal_exit" ]] || exit 76
        (( SECONDS < deadline )) || exit 75
        sleep 20
    done
    [[ $(cat "$prior_formal/$prior_formal_exit") == 0 ]]
fi
if [[ "${7:-}" == --resume-native-scoped ]]; then
    [[ $(cat "$previous/pair.exit") == 1 ]]
    global_stage=$(realpath -e "$(cat "$previous/global.path")")
    [[ "$global_stage" == "$previous/"* && $(cat "$global_stage/formal.exit") == 0 ]]
    cmp -- "$control/fixed-answer-65536.json" "$global_stage/fixed-answer-65536.json"
    grep -Fq 'assert len(native) <= measured["verify_rounds"]' "$previous/scoped.log"
    printf '%s\n' "$global_stage" >global.path
    cp -- "$previous/global-launch.json" global-launch.json
elif (( ${#tail_args[@]} )); then
    printf 'waiting-for-prior-prefix-pair\n' >pair.phase
    pid=$(cat "$previous/pair.pid")
    deadline=$((SECONDS + 5400))
    until [[ -s "$previous/pair.exit" ]]; do
        ps -p "$pid" -o args= | grep -Fq "$previous/" || [[ -s "$previous/pair.exit" ]] || exit 76
        (( SECONDS < deadline )) || exit 75
        sleep 20
    done
    [[ $(cat "$previous/pair.exit") == 0 ]]
else
    [[ $(cat "$previous/queue.exit") == 0 ]]
fi

for label in "${arms[@]}"; do
    destination=$(mktemp -d "$job/$label.XXXXXX")
    printf '%s\n' "$destination" >"$label.path"
    opts=()
    if [[ "$label" == scoped ]]; then opts=(--scoped); fi
    printf 'staging-%s-verify-prefix\n' "$label" >pair.phase
    python3 -B "$job/stage_cold64_verify_prefix.py" "$control" "$destination" "${opts[@]}" "${tail_args[@]}" >"$label-launch.json"
    printf 'running-%s-verify-prefix\n' "$label" >pair.phase
    bash "$destination/run_sglang_a3_tail_formal.sh" "$destination" "$control/smoke-reference" \
        "$pool" "$legacy" "$recipe" "" 65536 >"$label.log" 2>&1 &
    child=$!
    printf '%s\n' "$child" >"$label.pid"
    trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; exit 143' TERM
    wait "$child"
    trap 'exit 143' TERM
    [[ $(cat "$destination/formal.exit") == 0 ]]
    cmp -- "$control/fixed-answer-65536.json" "$destination/fixed-answer-65536.json"
done
printf 'paired-cold-verify-prefix-complete\n' >pair.phase
