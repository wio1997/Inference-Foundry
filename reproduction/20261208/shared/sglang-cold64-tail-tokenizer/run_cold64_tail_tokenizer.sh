#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(realpath -e -- "$1")
control=$(realpath -e -- "$2")
preceding=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
support=$(realpath -e -- "$6")
profile=65536
cd "$job"
exec {guard}>trial.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

printf 'waiting-for-preceding-formal-result\n' >trial.phase
pid=$(cat "$preceding/trial.pid")
deadline=$((SECONDS + 14400))
until [[ -s "$preceding/trial.exit" ]]; do
    ps -p "$pid" -o pid= | grep -q '[0-9]' || [[ -s "$preceding/trial.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 30
done
[[ $(cat "$preceding/trial.exit") == 0 ]]
model=$(realpath -e -- "$(cat "$control/model.path")")
dataset="$control/runtime/datasets/formal_input_$profile.jsonl"
manifest="$control/runtime/datasets/manifest.json"
python3 -B - "$dataset" "$manifest" "$profile" <<'PY'
from hashlib import sha256
from pathlib import Path
import json,sys
dataset, manifest = map(Path, sys.argv[1:3])
profile = int(sys.argv[3])
expected, = (row["sha256"] for row in json.loads(manifest.read_bytes())["profiles"]
             if row["phase"] == "formal" and row["input_tokens"] == profile)
assert sha256(dataset.read_bytes()).hexdigest() == expected
PY
printf 'checking-actual-cold-%s-tokenizer-on-cpu\n' "$profile" >trial.phase
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
if [[ -s cpu-proof.json ]]; then
    sha256sum --check --quiet --strict cpu-proof.sha256
    python3 -B -c 'import json,sys; x=json.load(open("cpu-proof.json")); assert x["exact_token_ids_for_all_texts"] and x["input_tokens_per_request"]==int(sys.argv[1]) and x["requests"]==16' "$profile"
else
    timeout --kill-after=15 300 docker run --rm --runtime runc --network none --cpus 4 --memory 10g \
    --label task=TASK-18 --label "task18.run=$(basename "$job")-tokenizer-cpu" \
    -e PYTHONPATH=/sgl-workspace/sglang/python -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -e ASCEND_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e TOKENIZERS_PARALLELISM=true -e RAYON_NUM_THREADS=4 \
    -v "$model:/model:ro" -v "$dataset:/formal-input.jsonl:ro" -v "$job:/diagnostic" \
    --entrypoint /bin/bash "$image" -c '
        set -e
        s=/sgl-workspace/sglang/python/sglang/srt
        printf "%s\n" \
            "edb5490cc635cad957df411b9d663152048ad180d054f707fd68d1c372babdfa  $s/managers/tokenizer_manager.py" \
            "a52ed01045e146dbddcd915f3ea1c0d15775207bebf26777df84bbaabb709ff6  $s/managers/async_dynamic_batch_tokenizer.py" \
            "4ee69594b51b6a21798d7a63b2b7876d0a42189acc143568949f5265d34f8da8  $s/arg_groups/fields/serving.py" \
            | sha256sum --check --strict --quiet
        exec python3 -B /diagnostic/check_dynamic_tokenizer.py /model /formal-input.jsonl \
            /diagnostic/cpu-proof.json --input-tokens "$1"
    ' tokenizer "$profile" >cpu-tokenizer.log 2>&1
fi
test -s cpu-proof.json
printf 'staging-cold-%s-dynamic-tokenizer\n' "$profile" >trial.phase
candidate=$(mktemp -d "$job/candidate.XXXXXX")
printf '%s\n' "$candidate" >candidate.path
python3 -B prepare_cold64_tail_tokenizer.py "$control" "$candidate" --input-tokens "$profile" >launch-contrast.json
printf 'running-cold-%s-dynamic-tokenizer\n' "$profile" >trial.phase
bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$control/smoke-reference" \
    "$pool" "$legacy" "$support/peer-support/recipe" "" "$profile" >formal.log 2>&1
[[ $(cat "$candidate/formal.exit") == 0 ]]
cmp -- "$control/fixed-answer-$profile.json" "$candidate/fixed-answer-$profile.json"
accepted=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -print -quit)
python3 -B export_sglang_receipt.py "$(dirname "$accepted")" \
    --reference-tools "$candidate/runtime" --profiles "$profile" >qualified-sqlite.json.next
mv -f -- qualified-sqlite.json.next qualified-sqlite.json
python3 -B audit_cold64_tail_tokenizer.py "$control" "$candidate" --input-tokens "$profile" >paired-tokenizer.json.next
mv -f -- paired-tokenizer.json.next paired-tokenizer.json
python3 -B audit_tail_tokenizer_activation.py "$candidate" "$accepted" >formal-tail-tokenizer-hits.json.next
mv -f -- formal-tail-tokenizer-hits.json.next formal-tail-tokenizer-hits.json
printf 'cold-%s-dynamic-tokenizer-formal-verified\n' "$profile" >trial.phase
