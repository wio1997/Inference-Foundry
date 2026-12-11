#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(realpath -e "$1")
compat=$(realpath -e "$2")
pool=$(realpath -e "$3")
legacy=$(realpath -e "$4")
cd "$root"
exec {guard}>suite.lock
flock -n "$guard"
[[ ! -f suite.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >suite.exit.next
    mv -f -- suite.exit.next suite.exit
}
trap finish EXIT
trap 'exit 143' TERM

vendor="$compat/vendor_strict_host_g2"
extension="$compat/candidate_build_g8/lib/_sglang_v41_a3_g4.cpython-312-aarch64-linux-gnu.so"
for stem in qli.131072 qli.262144 sparse.131072.8192 sparse.131072.12288 sparse.262144.8192 sparse.262144.12288; do
    IFS=. read -r engine end rows <<< "$stem"
    mkdir "$stem"
    printf '%s\n' "$stem" >suite.phase
    if [[ "$engine" == qli ]]; then
        cp qli/* "$stem/"
        bash "$stem/run_qli_12288_rows.sh" "$stem" "$vendor" "$extension" "$pool" "$legacy" \
            --ratio 2 --endpoint "$end" --direct-only >"$stem/controller.log" 2>&1
    else
        cp sparse/* "$stem/"
        bash "$stem/run_prefill_width_probe.sh" "$stem" "$vendor" "$extension" "$pool" "$legacy" \
            --rows "$rows" --endpoint "$end" --ratio 2 --trials 8 --storage-parity >"$stem/controller.log" 2>&1
    fi
    [[ $(cat "$stem/pipeline.exit") == 0 ]]
done
printf 'complete\n' >suite.phase
