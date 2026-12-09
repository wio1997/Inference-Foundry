#!/usr/bin/env bash
set -euo pipefail
umask 077

donor=$(realpath -e -- "$1")
work=$(realpath -e -- "$2")
predecessor=$(realpath -e -- "$3")
cd -- "$work"
exec {guard}>donor.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >"$work/donor.exit.next"
    mv -f -- "$work/donor.exit.next" "$work/donor.exit"
}
trap finish EXIT
trap 'exit 143' TERM
printf 'waiting-for-source-probe\n' >donor.phase
pid=$(cat "$predecessor/repeat.pid")
deadline=$((SECONDS + 3600))
until [[ -s "$predecessor/repeat.exit" ]]; do
    kill -0 "$pid" || [[ -s "$predecessor/repeat.exit" ]] || exit 76
    (( SECONDS < deadline )) || exit 75
    sleep 15
done
printf 'verifying-donor-recipes\n' >donor.phase

cd -- "$donor"
sha256sum --strict --quiet -c "$work/donor-assets.sha256"
stage=$(mktemp -d -- "$work/assets.XXXXXX")
mkdir -p -- "$stage/replay"
cp -a -- acquire_910c_node.sh launch_xllm_pr2844_ranks.sh model-controls.sha256 workload.sha256 \
    run_xllm_aisbench.py "$work/run_xllm_qualified_four_tiers.sh" "$work/verify_xllm_replay_result.py" "$stage/"

while IFS=$'\t' read -r profile runner source_run engine seed model gate client; do
    replay="$stage/replay/$profile"
    mkdir -- "$replay"
    cp -a -- "$runner" "$stage/run-replay-$profile.sh"
    cp -a -- "$seed/runtime" "$seed/triton-seed" "$seed/stage_triton_warmup_seed.py" "$replay/"
    ln -- "$engine" "$replay/xllm"
    cp -a -- "$model" "$replay/deepseek_v41.py"
    cp -a -- "$gate" "$replay/deepseek_v41_engram.py"
    cp -a -- "$client" "$replay/run_xllm_aisbench.py"
    if [[ "$profile" == 131072 ]]; then
        source=${engine%/*}
        cp -a -- "$source/executor.py" "$source/runtime_table" "$replay/"
    fi
    cp -a -- "$source_run/fixed-answer-$profile.json" "$replay/fixed-answer.json"
    python3 -B "$stage/verify_xllm_replay_result.py" "$source_run" >"$replay/rank-command-sha256.json"
    python3 -B "$stage/verify_xllm_replay_result.py" "$replay" "$source_run" "$profile" \
        >"$replay/donor-qualified.json"
done <"$work/qualified-recipes.tsv"

cd -- "$stage"
find . -type f -print0 | sort -z | xargs -0 sha256sum >"$work/replay-assets.sha256.next"
mv -- "$work/replay-assets.sha256.next" replay-assets.sha256
printf 'packaging-verified-runtime-and-delta\n' >"$work/donor.phase"
ln -- "$donor/payload.tar.gz" ./base.tar.gz
ionice -c 3 nice -n 14 tar -czf "$work/qualified-replay.tar.gz.next" .
mv -- "$work/qualified-replay.tar.gz.next" "$work/qualified-replay.tar.gz"
sha256sum "$work/qualified-replay.tar.gz" >"$work/qualified-replay.sha256"
printf 'donor-archive-ready\n' >"$work/donor.phase"
