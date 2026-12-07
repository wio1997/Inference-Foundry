#!/usr/bin/env bash
set -euo pipefail
umask 077

candidate=$(realpath -- "$1")
scratch=$(realpath -- "$2")
package=$(realpath -- "$(cat "$candidate/package-ready.txt")")
state=$(realpath -- "$(cat "$candidate/trial-engram-state.path")")
[[ "$package" == "$candidate/source/build/lib.linux-aarch64-cpython-312" ]]
[[ "$state" == "$candidate/engram-state."*"/engram_hash_state.bin" ]]
[[ $(cat "$candidate/build.exit") == 0 ]]
[[ $(git -C "$candidate/source" rev-parse HEAD) == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
cd "$candidate"
relative_state=${state#"$candidate/"}
files=(source/.git source/build/lib.linux-aarch64-cpython-312 "$relative_state" "${relative_state%.bin}.json")
files+=(trial-driver/queue_xllm_v41_eager_trial.sh trial-driver/run_xllm_cann93_bench.sh
    trial-driver/launch_xllm_pr2844_ranks.sh trial-driver/prepare_xllm_context.py engine.sha256 build.exit)
test "$(sha256sum "$package/xllm/xllm" | cut -d ' ' -f 1)" = "$(cat engine.sha256)"
find "${files[@]}" -type f -print0 | xargs -0 -r sha256sum >"$scratch/relayed-files.sha256"
tar -cf - "${files[@]}" -C "$scratch" relayed-files.sha256
