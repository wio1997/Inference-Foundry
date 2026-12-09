#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
diagnostic=$(realpath -e -- "$2")
instrumentation=$(realpath -e -- "$3")
cd -- "$job"
exec {guard}>prepare.lock
flock -n "$guard"
[[ ! -e prepare.exit && $(cat "$diagnostic/pair.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >prepare.exit.next
    mv -f -- prepare.exit.next prepare.exit
}
trap finish EXIT

printf '%s\n' \
    "27e98c8a201b109cdfbb466980fb02492a504185069ee7a62a158b49ba5ff76d  $instrumentation/llm_engine.py" \
    "d943a2b8b1a8db327577383a3c4797f5ba09d7221b5500f1043483b2cf3352fd  $instrumentation/task18_draft_prefix_trace.py" |
    sha256sum --check --strict
for mode in selected vote-off; do
    arm="$diagnostic/$mode"
    stage="$job/$mode"
    (cd -- "$arm" && sha256sum --check --strict --quiet packed-overlay.sha256 instrumented-launch.sha256)
    mkdir -- "$stage"
    for name in packed-overlay.sha256 model-overlay.json seed_physical_ca.py run_xllm_aisbench.py \
        probe_deepinfer_head32_quality.py moe_candidate.py; do
        cp -p -- "$arm/$name" "$stage/"
    done
    while read -r _ name; do
        cp -p -- "$arm/$name" "$stage/$name"
    done <"$arm/packed-overlay.sha256"
    cp -a --reflink=auto -- "$arm/packed-source" "$stage/"
    cp -p -- "$instrumentation/llm_engine.py" "$stage/packed-source/deepinfer/engine/llm_engine.py"
    cp -p -- "$instrumentation/task18_draft_prefix_trace.py" "$stage/packed-source/"
    python3 -B - "$arm/launch.sh" "$stage/launch.sh" <<'PY'
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
raw = source.read_bytes()
anchor = b'    -e DEEPINFER_TASK18_REQUEST_DRAFT_TRACE_DIR=/run-task/request-draft-trace\n'
insert = (b'    -e DEEPINFER_TASK18_PREFIX_TRACE_DIR=/run-task/draft-prefix-trace\n'
          b'    -e DEEPINFER_TASK18_PREFIX_TRACE_INPUT_SHA256=4bb48240a9f5cd0e4f087b77e6e63b3a307564bde0285a045ad4eaa2e3dc5ffc\n')
if raw.count(anchor) != 1 or insert in raw:
    raise ValueError('Unexpected request-counter launch')
destination.write_bytes(raw.replace(anchor, anchor + insert))
PY
    bash -n "$stage/launch.sh"
    (
        cd -- "$stage"
        sha256sum --check --strict --quiet packed-overlay.sha256
        sha256sum launch.sh seed_physical_ca.py packed-source/deepinfer/engine/llm_engine.py \
            packed-source/task18_request_draft_trace.py packed-source/task18_draft_prefix_trace.py >prefix-trace-inputs.sha256
    )
done
