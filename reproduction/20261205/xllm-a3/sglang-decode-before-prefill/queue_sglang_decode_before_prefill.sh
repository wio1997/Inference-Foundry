#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
stage=$(realpath -- "$2")
runtime=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
benchmark_lock=$(realpath -- "$6")
numeric=$(realpath -- "$7")
prior=$(realpath -- "$8")
[[ "$stage" == "$root/log/sglang-decode-before-prefill."* ]]
[[ "$prior" == "$root/log/deepinfer-inflight-routing."* ]]
[[ "$runtime" == "$root/sglang-fusion-inputs/two-donor-runtime."* ]]
[[ ! -e "$runtime/baseline/sglang/server.log" ]]
cd -- "$stage"
sha256sum --check --quiet SHA256SUMS
exec {guard_fd}>"$root/log/sglang-decode-before-prefill.lock"
flock -n "$guard_fd"

finish() {
    local code=$?
    printf '%s\n' "$code" >publish.exit.next
    mv -f -- publish.exit.next publish.exit
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 54000))
until [[ -s "$prior/route.exit" ]]; do
    (( SECONDS < deadline )) || exit 75
    read -r prior_pid <"$prior/route.pid"
    [[ "$prior_pid" =~ ^[0-9]+$ ]] || exit 76
    if ! ps -p "$prior_pid" -o pid= >/dev/null; then
        [[ -s "$prior/route.exit" ]] || exit 76
        break
    fi
    sleep 45
done

export TASK18_SGLANG_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_SGLANG_DONOR_ABLATION=decode-before-prefill TASK18_SGLANG_DEVICE_WAIT_SECONDS=10800
timeout --kill-after=45 24800 bash ./run_sglang_two_donor_smoke.sh "$runtime" "$pool" "$benchmark_lock" "$numeric"
out=$(cat "$root/log/active-sglang-two-donor-ablation-decode-before-prefill.txt")
[[ "$out" == "$runtime/ablation-decode-before-prefill."* && -s "$out/aisbench.log" ]]
printf '%s\n' "$out" >formal.path
grep -cF 'Published a decode result before launching a disjoint prefill round' "$runtime/baseline/sglang/server.log" >activated-workers.txt || exit 65
