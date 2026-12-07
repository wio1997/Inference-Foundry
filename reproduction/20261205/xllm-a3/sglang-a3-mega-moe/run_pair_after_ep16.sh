#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Staged SGLang pair required}")
prior=${2:?Preceding comparison or - required}
pool=$(realpath -- "${3:?Shared device lock directory required}")
legacy=$(realpath -- "${4:?Legacy device lock directory required}")
recipe=$(realpath -- "${5:?SGLang benchmark recipe required}")
peer=${6:?Probe peer required}
known_hosts=$(realpath -- "${7:?Trusted host keys required}")
probe=${8:?Remote probe directory required}
[[ "$peer" =~ ^[a-zA-Z0-9.-]+$ && "$probe" =~ ^/[a-zA-Z0-9_./-]+$ ]]
cd "$stage"
sha256sum --strict --quiet -c preparation.sha256
ssh_probe=(ssh -n -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=yes
    -o "UserKnownHostsFile=$known_hosts" "$peer")

printf 'waiting-ep16\n' >queue.phase
proof_wait=${TASK18_EP16_PROOF_WAIT_SECONDS:-7200}
[[ "$proof_wait" =~ ^[1-9][0-9]*$ ]]
deadline=$((SECONDS + proof_wait))
while :; do
    status=$("${ssh_probe[@]}" "cd '$probe' && if test -s probe.exit; then cat probe.exit; elif kill -0 \$(cat probe.pid) 2>/dev/null; then printf running; else printf missing; fi") || status=unreachable
    case "$status" in
        0) break ;;
        running|unreachable) ;;
        *) printf 'EP16 did not qualify: %s\n' "$status" >&2; exit 78 ;;
    esac
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
"${ssh_probe[@]}" "cd '$probe' && test \"\$(cat probe.exit)\" = 0 && cat probe.jsonl" >ep16-probe.jsonl.next
python3 -B - <<'PY'
import json
from pathlib import Path

decoder = json.JSONDecoder()
qualified = set()
for raw in Path("ep16-probe.jsonl.next").read_text().splitlines():
    line = raw.strip()
    while line.startswith("{"):
        row, end = decoder.raw_decode(line)
        line = line[end:].lstrip()
        if not row.get("expert_counts_match"):
            continue
        rank, rows = row["rank"], row["rows"]
        assert row["world"] == 16 and row["local_experts"] == 25 and not row["shared_expert"]
        assert len(row["replay_max_abs"]) == (0 if rows == 2048 else 4)
        assert (rank, rows) not in qualified
        qualified.add((rank, rows))
assert qualified == {(rank, rows) for rank in range(16) for rows in (5, 20, 2048)}
PY
mv ep16-probe.jsonl.next ep16-probe.jsonl
sha256sum ep16-probe.jsonl >ep16-probe.sha256

if [[ "$prior" != "-" ]]; then
    prior=$(realpath -- "$prior")
    printf 'waiting-preceding-pair\n' >queue.phase
    exec {prior_fd}<"$prior/pair.lock"
    flock -s -w 64800 "$prior_fd"
    test -s "$prior/pair.exit"
    exec {prior_fd}<&-
fi
printf 'acquiring-full-node\n' >queue.phase
exec bash run_pair.sh "$stage" "$pool" "$legacy" "$recipe"
