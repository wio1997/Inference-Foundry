#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
model=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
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

for layer in 1 2; do
    destination=$(mktemp -d "$job/mtp$layer.XXXXXX")
    printf '%s\n' "$destination" >"mtp$layer.path"
    while read -r digest file; do
        cp -- "$file" "$destination/"
    done <SHA256SUMS
    cp -- SHA256SUMS "$destination/"
    printf 'running-mtp%s\n' "$layer" >pair.phase
    bash "$destination/run_a3_wo_b_accumulation.sh" "$destination" "$model" "$pool" "$legacy" \
        draft-widths-explicit "mtp.$layer.attn.wo_b.weight" >"$destination/controller.log" 2>&1 &
    child=$!
    printf '%s\n' "$child" >"$destination/run.pid"
    trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; exit 143' TERM
    wait "$child"
    trap 'exit 143' TERM
    python3 -B "$destination/summarize_a3_wo_b_accumulation.py" "$destination/results" --rows 4 8 12 16 \
        >"$destination/proof.json.next"
    mv -- "$destination/proof.json.next" "$destination/proof.json"
done
printf 'mtp1-mtp2-verified\n' >pair.phase
