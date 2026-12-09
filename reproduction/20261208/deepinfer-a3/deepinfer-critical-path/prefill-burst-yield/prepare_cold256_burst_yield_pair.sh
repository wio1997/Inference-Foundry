#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
native=$(realpath -e -- "$3")
seed_helper=$(realpath -e -- "$4")
cd -- "$job"
exec {lock}>prepare.lock
flock -n "$lock"
[[ ! -e prepare.exit && $(cat "$reference/pair.exit") == 0 && $(cat "$native/build.exit") == 0 ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >prepare.exit.next
    mv -f -- prepare.exit.next prepare.exit
}
trap finish EXIT

arm="$reference/arm-1"
ref_run=$(realpath -e -- "$(cat "$arm/active-run.path")")
printf '%s\n' \
    "f70fe4c2f189661f3067350304fc15d5021179cc5b5fa1a0887afd529c1a056d  $arm/launch.sh" \
    "88fcdcba02995328a1d6baa0b1e004c30a1dbb366fffa4b1b7ad1c6060fcb5f4  $ref_run/aisbench/formal_262144_validated.json" \
    "de95a97ae3dd720967aaa22c0742bfbc99ccaf8433c73fe16df116fd51ea533b  $ref_run/fixed-answer-262144.json" \
    "bb0bc267da8d264553a718b94668f5f0373a93c2e58018b6aa78adefe9489541  $seed_helper" \
    "58ee30404b1b62fb894510655998b2f5f8c00c697f28c6b5e8b637e4e180a585  $native/SHA256SUMS" |
    sha256sum --check --strict
(cd -- "$native" && sha256sum --check --strict --quiet SHA256SUMS)
(cd -- "$arm" && sha256sum --check --strict --quiet packed-overlay.sha256)

python3 -B - "$arm/launch.sh" burst-yield-launch.sh <<'PY'
from pathlib import Path
import sys

source, destination = (Path(value) for value in sys.argv[1:])
raw = source.read_bytes()
env_anchor = b'  -e "DEEPINFER_PREFILL_VOTE_REQUIRES_FREE_SLOT=$TASK18_DEEPINFER_SLOT_VOTE"\n'
addition = b'  -e "DEEPINFER_MAX_CONSECUTIVE_PREFILL_STEPS=$TASK18_DEEPINFER_BURST_LIMIT"\n'
receipt_before = b'regular=envs.DEEPINFER_PREFILL_ATTEMPT_INTERVAL)))" >/run-task/prefill-vote-runtime.json'
receipt_after = b'regular=envs.DEEPINFER_PREFILL_ATTEMPT_INTERVAL,max_consecutive_prefill_steps=envs.DEEPINFER_MAX_CONSECUTIVE_PREFILL_STEPS)))" >/run-task/prefill-vote-runtime.json'
if any(raw.count(anchor) != 1 for anchor in (env_anchor, receipt_before)) or addition in raw:
    raise ValueError('The production launch or runtime receipt changed')
variant = raw.replace(env_anchor, env_anchor + addition).replace(receipt_before, receipt_after)
if variant.replace(addition, b'').replace(receipt_after, receipt_before) != raw:
    raise ValueError('The launcher changed outside the candidate option and its receipt')
destination.write_bytes(variant)
PY
bash -n burst-yield-launch.sh
for limit in 0 16; do
    target="$job/arm-$limit"
    mkdir -- "$target"
    for name in packed-overlay.sha256 model-overlay.json run_xllm_aisbench.py probe_deepinfer_head32_quality.py moe_candidate.py; do
        cp -p -- "$arm/$name" "$target/"
    done
    while read -r _ name; do cp -p -- "$arm/$name" "$target/$name"; done <"$arm/packed-overlay.sha256"
    cp -a --reflink=auto -- "$arm/packed-source" "$target/"
    cp -p -- "$seed_helper" "$target/seed_physical_ca.py"
    cp -p -- burst-yield-launch.sh "$target/launch.sh"
    (cd -- "$target" && sha256sum --check --strict --quiet packed-overlay.sha256 && sha256sum launch.sh seed_physical_ca.py >burst-inputs.sha256)
done
cmp -- arm-0/burst-inputs.sha256 arm-16/burst-inputs.sha256
