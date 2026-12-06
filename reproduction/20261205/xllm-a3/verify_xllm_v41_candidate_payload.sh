#!/usr/bin/env bash
set -euo pipefail
umask 077

candidate=$(realpath -- "$1")
cd "$candidate"
sha256sum -c --quiet relayed-files.sha256
[[ $(git -C source rev-parse HEAD) == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
[[ $(cat build.exit) == 0 ]]
package="$candidate/source/build/lib.linux-aarch64-cpython-312"
[[ $(sha256sum "$package/xllm/xllm" | cut -d ' ' -f 1) == "$(cat engine.sha256)" ]]
states=("$candidate"/engram-state.*/engram_hash_state.bin)
[[ "${#states[@]}" == 1 && -s "${states[0]}" && -s "${states[0]%.bin}.json" ]]
for path in trial-driver/*.sh; do bash -n "$path"; done
printf '%s\n' "$package" >package-ready.txt
printf '%s\n' "${states[0]}" >trial-engram-state.path
printf 'Verified %s files\n' "$(wc -l <relayed-files.sha256)"
