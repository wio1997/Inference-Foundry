#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
metrics_tools=$(realpath -e "$5")
prior=$(realpath -e "$6")
cd "$job"
exec {guard}>queue.lock
flock -n "$guard"
[[ ! -e queue.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >queue.exit.next
    mv -f -- queue.exit.next queue.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-completed-pair\n' >queue.phase
pid=$(cat "$prior/controller.pid")
deadline=$((SECONDS + 3600))
until [[ -s "$prior/pair.exit" ]]; do
    [[ $(readlink -f "/proc/$pid/cwd" 2>/dev/null) == "$prior" || -s "$prior/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$prior/pair.exit") == 0 ]] || exit 77
sha256sum --check --quiet --strict SHA256SUMS
python3 -B - "$prior/paired.json" >selection.json <<'PY'
from pathlib import Path
import json,sys

p = json.loads(Path(sys.argv[1]).read_bytes())
assert p["matched_requests"] == 32 and p["matched_initial_wave"] == 16
a, b = (p[key]["metrics"] for key in ("control", "two-wave"))
ttft_gained = b["mean_ttft_ms"] < a["mean_ttft_ms"] or b["p99_ttft_ms"] < a["p99_ttft_ms"]
tail_or_throughput_lost = b["p99_tpot_ms"] > a["p99_tpot_ms"] or b["tps"] < a["tps"]
print(json.dumps({"control": a, "two_wave": b, "run_pure_prefill": ttft_gained and tail_or_throughput_lost}, indent=2))
PY
if ! python3 -B -c 'import json,sys; sys.exit(not json.load(open("selection.json"))["run_pure_prefill"])'; then
    printf 'pure-prefill-not-selected\n' >queue.phase
    exit 0
fi
old=$(realpath -e -- "$(cat "$prior/control.path")")
[[ "$old" == "$prior/"* ]]
name=$(cat "$old/name")
! docker inspect "$name" >/dev/null 2>&1 || exit 73

printf 'preflight\n' >queue.phase
fixture=$(mktemp -d "$job/preflight.XXXXXX")
python3 -B stage_c256_pure_prefill_wave_trial.py "$reference" "$fixture" native_dp_attn.py >preflight-binding.json
python3 -B - "$fixture" "$old" <<'PY' >preflight-scope.json
from pathlib import Path
import json,sys
from audit_c256_pure_prefill_wave_trial import scope
print(json.dumps(scope(*map(Path, sys.argv[1:])), indent=2))
PY
printf 'running-pure-prefill\n' >queue.phase
bash run_c256_pure_prefill_wave_trial.sh "$job" "$reference" "$pool" "$legacy" "$metrics_tools" "$prior"
printf 'audited\n' >queue.phase
