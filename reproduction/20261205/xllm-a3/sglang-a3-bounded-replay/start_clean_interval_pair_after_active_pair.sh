set -euo pipefail
umask 077
w=$1
prior=$2
cd "$w"
finish() { local rc=$?; printf '%s\n' "$rc" >deferred-start.exit.next; mv -f -- deferred-start.exit.next deferred-start.exit; }
trap finish EXIT
pid=$(cat "$prior/pair.pid")
deadline=$((SECONDS+14400))
printf 'waiting-32k-128k-interval-pair\n' >deferred-start.phase
until test -s "$prior/pair.exit"; do
  kill -0 "$pid" || test -s "$prior/pair.exit" || exit 76
  (( SECONDS < deadline )) || exit 75
  sleep 30
done
status=$(cat "$prior/pair.exit")
printf 'prior-pair-exit=%s\n' "$status"
test "$status" = 0
printf 'revalidating-and-staging-cold256-pair\n' >deferred-start.phase
bash prepare.sh "$w"
printf 'cold256-pair-controller-created\n' >deferred-start.phase
