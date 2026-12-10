#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
previous=$(realpath -e "$3")
pool=$(realpath -e "$4")
legacy=$(realpath -e "$5")
recipe=$(realpath -e "$6")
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
[[ $(cat "$previous/queue.exit") == 0 ]]

for label in global scoped; do
    destination=$(mktemp -d "$job/$label.XXXXXX")
    printf '%s\n' "$destination" >"$label.path"
    opts=()
    if [[ "$label" == scoped ]]; then opts=(--scoped); fi
    printf 'staging-%s-verify-prefix\n' "$label" >pair.phase
    python3 -B "$job/stage_cold64_verify_prefix.py" "$control" "$destination" "${opts[@]}" >"$label-launch.json"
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
