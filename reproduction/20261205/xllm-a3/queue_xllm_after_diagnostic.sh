#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
diagnostic=$(realpath -- "$2")
candidate=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
previous=$(realpath -- "$7")
[[ "$diagnostic" == "$root"/log/v41-acl-candidate.* ]]
[[ "$candidate" == "$root"/log/v41-acl-candidate.* && "$candidate" != "$diagnostic" ]]
[[ "$previous" == "$root"/log/v41-acl-candidate.* && "$candidate" != "$previous" ]]
cd -- "$candidate/trial-driver"
[[ $(cat "$candidate/build.exit") == 0 && ! -e trial.exit ]]
exec {pending_fd}>after-diagnostic.lock
flock -n "$pending_fd"

finish() {
    local code=$?
    printf '%s\n' "$code" >after-diagnostic.exit.next
    mv -f -- after-diagnostic.exit.next after-diagnostic.exit
}
trap finish EXIT
trap 'exit 143' TERM

diagnostic_driver="$diagnostic/trial-driver"
deadline=$((SECONDS + 18000))
until [[ -s "$diagnostic_driver/trial.exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    read -r diagnostic_pid <"$diagnostic_driver/trial.pid"
    [[ "$diagnostic_pid" =~ ^[0-9]+$ ]] || exit 76
    if ! ps -p "$diagnostic_pid" -o pid= >/dev/null; then
        [[ -s "$diagnostic_driver/trial.exit" ]] || exit 76
        break
    fi
    sleep 30
done

pointer="$root/log/active-v41-acl-candidate.txt"
[[ $(cat "$pointer") == "$previous" && -s "$previous/trial-driver/trial.exit" ]]
printf '%s\n' "$candidate" >"$candidate/formal-pointer.next"
mv -f -- "$candidate/formal-pointer.next" "$pointer"

TASK18_XLLM_LOCAL_ACL_BENCH=1 bash ./queue_xllm_v41_eager_trial.sh \
    "$root" "$candidate" "$model" "$pool" "$legacy"
