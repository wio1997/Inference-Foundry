#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
predecessor=$(realpath -e -- "$2")
reference=$(realpath -e -- "$3")
image_receipt=$(realpath -e -- "$4")
pool=$(realpath -e -- "$5")
legacy=$(realpath -e -- "$6")
cd "$stage"
exec {guard}>primary.lock
flock -n "$guard"
trap 'status=$?; printf "%s\n" "$status" >primary.exit.next; mv -f primary.exit.next primary.exit' EXIT
sha256sum --check --strict upload.sha256

printf 'waiting-for-primary-xllm-cold32-overlap\n' >primary.phase
if [[ ! -s "$predecessor/repeat.exit" ]]; then
    pid=$(cat "$predecessor/repeat.pid")
    deadline=$((SECONDS + 21600))
    until [[ -s "$predecessor/repeat.exit" ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/repeat.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 30
    done
fi
[[ $(cat "$predecessor/repeat.exit") == 0 ]]

printf 'running-primary-native-shared-cold64\n' >primary.phase
bash "$stage/run_sglang_cann93_model_smoke.sh" "$stage" "$reference" "$image_receipt" "$pool" "$legacy" \
    native-shared "$stage/component-receipts/geometry" "$stage/component-receipts/routed" \
    "$stage/component-receipts/kernel" 65536
[[ $(cat "$stage/smoke.exit") == 0 && -s "$stage/formal-independent.json" ]]
printf 'primary-native-shared-cold64-qualified\n' >primary.phase
