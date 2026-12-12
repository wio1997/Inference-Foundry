#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
prior=$(realpath -e "$2")
reference=$(realpath -e "$3")
selected=$(realpath -e "$4")
pool=$(realpath -e "$5")
legacy=$(realpath -e "$6")
tools=$(realpath -e "$7")
targets=$(realpath -e "$8")
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -f -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

printf 'waiting-for-ready-copy\n' >run.phase
pid=$(cat "$prior/controller.pid")
deadline=$((SECONDS + 5400))
until [[ -s "$prior/run.exit" ]]; do
    [[ $(readlink -f "/proc/$pid/cwd" 2>/dev/null) == "$prior" || -s "$prior/run.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$prior/run.exit") == 0 ]]
python3 -B - "$prior/comparison.json" "$targets" <<'PY' >selection.json
from hashlib import sha256
from pathlib import Path
import json
import sys
comparison, target_file = map(Path, sys.argv[1:])
prior = json.loads(comparison.read_bytes())
threshold = target_file.read_bytes()
assert sha256(threshold).hexdigest() == "ee6bf3e1deb5bc6fbed92f03aa97448e0270b2629c9ca82fec791409e3f9366c"
gates, = (p["metrics"] for p in json.loads(threshold)["profiles"] if p["input_tokens"] == 262144)
names = {"output_tps": "tps", "ttft_mean_ms": "mean_ttft_ms", "ttft_p99_ms": "p99_ttft_ms",
         "tpot_mean_ms": "mean_tpot_ms", "tpot_p99_ms": "p99_tpot_ms"}
ready = prior["ready_copy"]
checks = {key: ready["metrics"][value] >= gates[key]["fusion_target"] if key == "output_tps"
          else ready["metrics"][value] <= gates[key]["fusion_target"] for key, value in names.items()}
counts = ready["readback_counters"]["rank_deltas"].values()
blocked = sum(r.get("producer_pending", 0) for r in counts)
print(json.dumps({"prior_threshold_checks": checks, "reported_producer_pending": blocked,
                  "run_slot_copy": not all(checks.values()) and blocked > 0}, indent=2))
PY
if ! python3 -B -c 'import json,sys; sys.exit(not json.load(open("selection.json"))["run_slot_copy"])'; then
    printf 'slot-copy-not-selected\n' >run.phase
    exit 0
fi
previous=$(realpath -e -- "$(cat "$prior/candidate.path")")
[[ "$previous" == "$prior/candidate."* ]]
! docker inspect "$(cat "$previous/name")" >/dev/null 2>&1 || exit 73

arm=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$arm" >candidate.path
printf 'staging\n' >run.phase
python3 -B stage_c256_slot_seq_readback.py "$reference" "$selected" "$arm" overlap_utils.native.py >source-binding.json
printf 'running-slot-copy\n' >run.phase
bash "$arm/run_sglang_a3_tail_formal.sh" "$arm" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/peer-support/recipe" "" 262144 >candidate.log 2>&1
cmp -- "$selected/fixed-answer-262144.json" "$arm/fixed-answer-262144.json"
python3 -B audit_c256_npu_seq_readback.py "$selected" "$arm" "$tools" --candidate-label slot_copy >comparison.json.next
mv -f -- comparison.json.next comparison.json
printf 'audited\n' >run.phase
