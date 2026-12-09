#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e -- "$1")
datasets=$(realpath -e -- "$2")
model=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
url=$5
digest=$6
cd -- "$work"
exec {guard}>qualified-replay-import.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >qualified-replay-import.exit.next
    mv -f -- qualified-replay-import.exit.next qualified-replay-import.exit
}
trap finish EXIT
trap 'exit 143' TERM
[[ $(cat vllm-reference.exit) == 0 ]]

printf 'receiving-donor-package\n' >qualified-replay-import.phase
archive=$(mktemp -- "$work/xllm-qualified-replay.XXXXXX.tar.gz")
curl --fail --silent --show-error --noproxy '*' --connect-timeout 8 --max-time 1800 \
    --retry 6 --retry-delay 20 --retry-max-time 240 "$url" -o "$archive"
printf '%s  %s\n' "$digest" "$archive" | sha256sum --strict --quiet -c -
delta=$(mktemp -d -- "$work/xllm-qualified-delta.XXXXXX")
tar --no-same-owner -xzf "$archive" -C "$delta"
printf '%s  %s\n' 257cbb00d706d75af0fdbab7ae796005ae20c6a1234edb36283205175cc9b059 "$delta/base.tar.gz" |
    sha256sum --strict --quiet -c -
(cd -- "$delta" && sha256sum --strict --quiet -c replay-assets.sha256)

printf 'preparing-four-profile-runtime\n' >qualified-replay-import.phase
runtime=$(mktemp -d -- "$work/xllm-qualified-replay-runtime.XXXXXX")
tar --no-same-owner -xzf "$delta/base.tar.gz" -C "$runtime"
mkdir -p -- "$runtime/datasets-verified"
cp --reflink=auto -- "$datasets"/{warmup,formal}_input_{32768,65536,131072,262144}.jsonl "$runtime/datasets-verified/"
for src in "$delta"/*; do
    [[ "${src##*/}" == base.tar.gz ]] || cp -a -- "$src" "$runtime/"
done
printf '%s\n' "$runtime" >xllm-qualified-replay.path
bash "$runtime/run_xllm_qualified_four_tiers.sh" "$runtime" "$model" "$pool" "$work" preflight
printf 'running-four-qualified-xllm-tiers\n' >qualified-replay-import.phase
bash "$runtime/run_xllm_qualified_four_tiers.sh" "$runtime" "$model" "$pool" "$work" run
printf 'four-xllm-tiers-completed\n' >qualified-replay-import.phase
