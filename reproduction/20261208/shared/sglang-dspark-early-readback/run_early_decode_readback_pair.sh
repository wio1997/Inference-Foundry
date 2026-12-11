#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
shadow=$(realpath -e "$5")
cd "$job"
exec {guard}>pair.lock
flock -n "$guard"
[[ ! -e pair.exit && $(cat "$shadow/audit.exit") == 0 ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
python3 -B - "$shadow/early-readback-audit.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as receipt:
    evidence = json.load(receipt)
assert evidence["mode"] == "shadow"
assert set(evidence["formal_sampled_markers_by_rank"]) == {str(rank) for rank in range(16)}
PY
for mode in native early; do
    mkdir "$mode"
    cp -p -- run_early_decode_readback.sh run_early_decode_readback_pair.sh \
        stage_early_decode_readback.py prepare_early_decode_readback.py \
        audit_early_decode_readback.py audit_early_decode_readback_pair.py \
        audit_shadow_readiness_cohorts.py check_early_decode_readback.py \
        stage_early_prefill.py stage_graph_query_readback.py stage_cold64_extend_handoff.py \
        stage_fuseep_batch_validation_formal.py prepare_cold64_tail_tokenizer.py \
        prepare_fuseep_batch_validation.py prepare_graph_query_readback.py dp_sync_shm.py \
        native_dspark_worker_v2.py SHA256SUMS "$mode/"
    printf 'running-%s\n' "$mode" >pair.phase
    bash "$mode/run_early_decode_readback.sh" "$job/$mode" "$reference" "$pool" "$legacy" "$mode" \
        >"$mode.controller.log" 2>&1
done
printf '%s\n' paired-and-fixed-answers-passed >pair.phase
