#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e "$1")
control=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
support=$(realpath -e "$5")
cd "$job"
exec {run_guard}>trial.lock
flock -n "$run_guard"
[[ ! -e trial.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

tokenizer=/sgl-workspace/sglang/python/sglang/srt/managers/tokenizer_manager.py
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
printf 'extracting-pinned-tokenizer-source\n' >trial.phase
docker run --rm --runtime runc --network none --cpus 1 --memory 512m \
    --label task=TASK-18 --label "task18.run=$(basename "$job")-source" \
    --entrypoint /bin/cat "$image" "$tokenizer" >tokenizer_manager.py
printf '%s  tokenizer_manager.py\n' \
    edb5490cc635cad957df411b9d663152048ad180d054f707fd68d1c372babdfa | sha256sum -c --quiet

for arm in control dynamic; do
    printf 'staging-%s\n' "$arm" >trial.phase
    candidate=$(mktemp -d "$job/$arm.XXXXXX")
    printf '%s\n' "$candidate" >"$arm.path"
    python3 -B stage_cold64_verify_diagnostic.py "$control" "$candidate" tokenizer_manager.py "$arm" \
        >"$arm.launch.json.next"
    mv -f -- "$arm.launch.json.next" "$arm.launch.json"
done

for arm in control dynamic; do
    candidate=$(cat "$arm.path")
    printf 'running-%s\n' "$arm" >trial.phase
    bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
        "$pool" "$legacy" "$support/peer-support/recipe" "" 65536 >"$arm.formal.log" 2>&1
    [[ $(cat "$candidate/formal.exit") == 0 ]]
    cmp -- "$control/fixed-answer-65536.json" "$candidate/fixed-answer-65536.json"
    python3 -B audit_cold64_verify_requests.py "$candidate" --arm "$arm" >"$arm.verify.json.next"
    mv -f -- "$arm.verify.json.next" "$arm.verify.json"
done
printf 'diagnostic-pair-verified\n' >trial.phase
