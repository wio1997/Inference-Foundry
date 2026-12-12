#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
reference=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
calibration=$(realpath -e "$5")
cd "$job"
exec {guard}>diagnostic.lock
flock -n "$guard"
[[ ! -e diagnostic.exit && $(cat "$reference/pair.exit") == 0 ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >diagnostic.exit.next
    mv -- diagnostic.exit.next diagnostic.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
printf 'waiting-calibration\n' >diagnostic.phase
deadline=$((SECONDS + 3600))
until [[ -s "$calibration/calibration.exit" ]]; do
    if ! kill -0 "$(cat "$calibration/controller.pid")" 2>/dev/null; then
        [[ -s "$calibration/calibration.exit" ]] || exit 76
    fi
    ((SECONDS < deadline)) || exit 75
    sleep 10
done
[[ $(cat "$calibration/calibration.exit") == 0 ]]

candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
printf 'staging\n' >diagnostic.phase
packed_graph=()
if [[ -f packed-graph-proof.json ]]; then
    packed_graph=(--graph-source native_decode_cuda_graph_runner.py --graph-proof packed-graph-proof.json)
fi
headroom=()
if [[ -f kv-capacity.txt ]]; then
    headroom=(--kv-capacity "$(cat kv-capacity.txt)")
fi
python3 -B stage_tp4_adaptive_verification.py "$reference/control" "$candidate" native_dspark_planner.py "$calibration" \
    --trace-worker-source native_dspark_worker_v2.py \
    --window-source native_dspark_verify_window.py --window-proof ascend-ragged-window-proof.json \
    --metadata-proof ascend-ragged-metadata-proof.json "${packed_graph[@]}" "${headroom[@]}" >source-binding.json
printf 'serving\n' >diagnostic.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$reference/smoke-reference" \
    "$pool" "$legacy" "$reference/readiness-recipe" "" 65536 >service-and-benchmark.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$reference/control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
python3 -B audit_tp4_adaptive_diagnostic.py "$candidate" >diagnostic-audit.json.next
mv -- diagnostic-audit.json.next diagnostic-audit.json
printf 'audited\n' >diagnostic.phase
