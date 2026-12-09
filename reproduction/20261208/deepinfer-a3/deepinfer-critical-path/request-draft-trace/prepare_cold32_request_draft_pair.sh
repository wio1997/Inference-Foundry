#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
selected=$(realpath -e -- "$2")
vote_pair=$(realpath -e -- "$3")
bundle=$(realpath -e -- "$4")
instrumentation=$(realpath -e -- "$5")
cd -- "$job"
exec {lock}>prepare.lock
flock -n "$lock"
[[ ! -e prepare.exit && $(cat "$selected/pacing.exit") == 0 && $(cat "$vote_pair/pair.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >prepare.exit.next
    mv -f -- prepare.exit.next prepare.exit
}
trap finish EXIT

printf '%s\n' \
    "c61b62e18c2fef17a7f5f2c3123b6682b61c3801911fe828629f368435db62a5  $instrumentation/prepare_request_draft_trace.py" \
    "44311ad3e3facb49f9253f4fb000b6819a0a2c576b3e78351e7704fff28297ff  $instrumentation/task18_request_draft_trace.py" \
    "d04bc924501e79d3ef833396a97d1ba1fac1abc0e9fbc718f2b836c6d68742db  $bundle/SHA256SUMS" |
    sha256sum --check --strict
(cd -- "$bundle" && sha256sum --check --quiet --strict SHA256SUMS)

for mode in selected vote-off; do
    if [[ "$mode" == selected ]]; then
        source_arm="$selected/arm"
        prior_launch="$source_arm/run_yoco140_alltoall_any4.sh"
        launch_digest=3a5dab1affbd35fcf09d2c490525905a737d3fb1ef0ff6efd531f94e73dea5b4
        formal_digest=642fc3c9fddc9da883a84eaa747707009101105736c13f033742d57b20a7b836
    else
        source_arm="$vote_pair/arm-0"
        prior_launch="$source_arm/launch.sh"
        launch_digest=e5753c1c69b6b6e2d0fe6fac3c5353a9262d0f1f03a7c3fb0b038e7fda320edb
        formal_digest=8c6414d324c403523fcbf20311291043971bc728619dd4642e7e469153e8d641
    fi
    formal_run=$(realpath -e -- "$(cat "$source_arm/active-run.path")")
    printf '%s\n' \
        "$launch_digest  $prior_launch" \
        "$formal_digest  $formal_run/aisbench/formal_32768_validated.json" \
        "3ea9e948ee0ef2e9e90e20c3e7c17b93d4bf0e842922b7285b0e102d2a6b6087  $formal_run/fixed-answer-32768.json" |
        sha256sum --check --strict
    (cd -- "$source_arm" && sha256sum --check --strict --quiet packed-overlay.sha256)
    stage="$job/$mode"
    mkdir -- "$stage"
    for name in packed-overlay.sha256 model-overlay.json run_xllm_aisbench.py probe_deepinfer_head32_quality.py moe_candidate.py; do
        cp -p -- "$source_arm/$name" "$stage/"
    done
    while read -r _ name; do
        cp -p -- "$source_arm/$name" "$stage/$name"
    done <"$source_arm/packed-overlay.sha256"
    cp -a --reflink=auto -- "$source_arm/packed-source" "$stage/"
    cp -p -- "$vote_pair/arm-0/seed_physical_ca.py" "$stage/"
    cp -p -- "$instrumentation/task18_request_draft_trace.py" "$stage/packed-source/"
    engine="$stage/packed-source/deepinfer/engine/llm_engine.py"
    python3 -B "$instrumentation/prepare_request_draft_trace.py" "$engine" "$stage/engine.instrumented.py" >"$stage/engine-probe.json"
    mv -- "$stage/engine.instrumented.py" "$engine"
    python3 -B - "$prior_launch" "$stage/launch.sh" <<'PY'
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
original = source.read_bytes()
anchor = b'    -e DEEPINFER_TASK18_PACKED_PREFILL=1\n'
observer = b'    -e DEEPINFER_TASK18_REQUEST_DRAFT_TRACE_DIR=/run-task/request-draft-trace\n'
if original.count(anchor) != 1 or observer in original:
    raise ValueError('Cannot bind the observer to the measured launch')
candidate = original.replace(anchor, anchor + observer)
assert candidate.replace(observer, b'') == original
destination.write_bytes(candidate)
PY
    bash -n "$stage/launch.sh"
    (
        cd -- "$stage"
        sha256sum --check --strict --quiet packed-overlay.sha256
        sha256sum launch.sh seed_physical_ca.py packed-source/deepinfer/engine/llm_engine.py \
            packed-source/task18_request_draft_trace.py >instrumented-launch.sha256
    )
done
