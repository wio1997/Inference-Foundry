#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
peer=$2
peer_archive=$3
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
[[ "$peer" =~ ^[a-zA-Z0-9@._-]+$ && "$peer_archive" =~ ^/data/[[:alnum:]_./-]+$ ]]
cd "$root"
exec {guard}>image-recovery.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >image-recovery.exit.next; mv -- image-recovery.exit.next image-recovery.exit; }
trap finish EXIT
trap 'exit 143' TERM
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
peek() { [[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image" 2>/dev/null || true) == "$image arm64" ]]; }
ssh_peer=(ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 "$peer")

deadline=$((SECONDS + 2700))
until rc=$("${ssh_peer[@]}" "cat '$peer_archive/relay.exit'" 2>/dev/null); do
    if peek; then exit 0; fi
    (( SECONDS < deadline )) || exit 73
    sleep 15
done
test "$rc" = 0
if peek; then exit 0; fi
test "$("${ssh_peer[@]}" "cat '$peer_archive/exact-image-id.txt'")" = "$image"
"${ssh_peer[@]}" "cat '$peer_archive/image.sha256'" >verified-relay.sha256
timeout --kill-after=20 1200 "${ssh_peer[@]}" "ionice -c 3 nice -n 15 cat '$peer_archive/xllm-arm64.tar.zst'" >xllm-arm64.tar.zst.next
mv -- xllm-arm64.tar.zst.next xllm-arm64.tar.zst
ionice -c 3 nice -n 15 sha256sum --check --quiet verified-relay.sha256

if peek; then exit 0; fi
# Interrupt only this task's retrying client, once the replacement is verified.
if [[ ! -s pull.exit ]]; then
    grep -q '^0256130787b2: Retrying' pull.log
    if client=$(python3 - "$root" "$(cat pull.pid)" <<'PY'
import sys
from pathlib import Path
root, pid = Path(sys.argv[1]), sys.argv[2]
proc = Path("/proc") / pid
owner = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
assert str(root / "pull-image.sh").encode() in owner or owner[-1] == b"./pull-image.sh"
assert (proc / "cwd").resolve() == root
children = (proc / "task" / pid / "children").read_text().split()
targets = []
for child in children:
    args = (Path("/proc") / child / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    if Path(args[0].decode()).name == "timeout" and b"docker" in args and b"pull" in args:
        targets.append(child)
target, = targets
print(target)
PY
    ); then
        kill -TERM "$client" || test -s pull.exit
    elif peek; then
        exit 0
    fi
    deadline=$((SECONDS + 120))
    until [[ -s pull.exit ]]; do
        (( SECONDS < deadline )) || exit 76
        sleep 2
    done
fi
if peek; then exit 0; fi
test ! -s "$(cat diagnostic.path)/active-diagnostic.path"

ionice -c 3 nice -n 12 zstd -q -dc xllm-arm64.tar.zst |
    timeout --kill-after=20 1200 docker load >relay-load.log 2>&1
peek
printf '%s\n' "$image" >image-verified.txt

# The first waiters terminate on the recorded registry failure. Contain their
# original receipts before starting the same immutable profile using the relay.
deadline=$((SECONDS + 120))
until [[ -s peer-profile.exit && -s capture-audit/export.exit ]]; do
    (( SECONDS < deadline )) || exit 76
    sleep 2
done
test "$(cat peer-profile.exit)" != 0
test ! -s "$(cat diagnostic.path)/active-diagnostic.path"
mkdir registry-attempt
mv -- peer-profile.exit peer-profile.pid peer-profile.log registry-attempt/
mv -- capture-audit/export.exit capture-audit/export-watch.log capture-audit/export-watch.pid registry-attempt/
cp pull.exit pull.log registry-attempt/
cp run_xllm_decode_profile_peer.relay.sh run_xllm_decode_profile_peer.sh
nohup nice -n 10 bash ./run_xllm_decode_profile_peer.sh "$root" "$pool" "$legacy" >peer-profile.log 2>&1 </dev/null &
printf '%s\n' "$!" >peer-profile.pid
nohup nice -n 10 bash "$root/capture-audit/watch_xllm_decode_profile_peer.sh" "$root" "$root/capture-audit" >capture-audit/export-watch.log 2>&1 </dev/null &
printf '%s\n' "$!" >capture-audit/export-watch.pid
