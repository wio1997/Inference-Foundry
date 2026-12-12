#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
recipe=$(realpath -e "$5")
private_probes=$(realpath -e "$6")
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

for arm in folded eager; do
    stage=$(mktemp -d "$job/$arm.XXXXXX")
    printf '%s\n' "$stage" >"$arm.path"
    printf 'staging-%s\n' "$arm" >pair.phase
    python3 -B stage_cold32_fixed_prefix.py "$control" "$stage" native_dspark_worker_v2.py "$private_probes" "$arm" \
        >"$arm-binding.json"
    printf 'running-%s\n' "$arm" >pair.phase
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$control/smoke-reference" "$pool" "$legacy" "$recipe" "" 32768 \
        >"$arm.log" 2>&1
    [[ $(cat "$stage/formal.exit") == 0 ]]
    cmp -- "$control/fixed-answer-32768.json" "$stage/fixed-answer-32768.json"
done

python3 -B - <<'PY' >pair-audit.json.next
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

receipts = []
digests = []
for arm in ("folded", "eager"):
    stage = Path(Path(arm + ".path").read_text().strip())
    raw = (stage / "probe.json").read_bytes()
    receipts.append(json.loads(raw))
    digests.append(sha256(raw).hexdigest())
folded, eager = receipts
assert folded["private_prefixes_sha256"] == eager["private_prefixes_sha256"]
folded = {p["probe_id"]:p for p in folded["probes"]}
eager = {p["probe_id"]:p for p in eager["probes"]}
assert folded.keys() == eager.keys()
counts = Counter()
for key, a in folded.items():
    b = eager[key]
    assert a["input_ids_sha256"] == b["input_ids_sha256"] and a["cohort"] == b["cohort"]
    assert not b["first_proposal_folded"], "Disabled proposal was recorded as folded"
    if not a["first_proposal_folded"]:
        continue
    counts["same_input_different_paths"] += 1
    counts["different_first_draft"] += a["first_draft_ids_sha256"] != b["first_draft_ids_sha256"]
    same_target = all(a[field] == b[field] for field in ("first_target_graph", "first_target_folded"))
    counts["same_first_target_modes"] += same_target
    counts["different_first_commit_count_with_same_target_modes"] += (
        same_target and a["first_committed_tokens"] != b["first_committed_tokens"]
    )
    counts["different_completion"] += a["output_ids_sha256"] != b["output_ids_sha256"]
print(json.dumps({"scope":"Fixed-prefix proposal comparison. Target verify routing may change when the proposal mode changes. Diagnostic only.",
                  "paired_probes":len(folded),"compared":dict(counts),"arm_receipt_sha256":digests},indent=2))
PY
mv -- pair-audit.json.next pair-audit.json
printf 'audited\n' >pair.phase
