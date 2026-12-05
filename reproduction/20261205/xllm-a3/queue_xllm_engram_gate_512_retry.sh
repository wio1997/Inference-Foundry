#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"

deadline=$((SECONDS + 45500))
until [[ -s log/vllm-reference-single.exit ]]; do
  ((SECONDS < deadline)) || exit 75
  sleep 30
done

[[ $(cat log/xllm-smoke-pr2844.exit) == 0 && $(cat log/xllm-aisbench-pr2844.exit) == 1 ]]
previous=$(cat log/active-xllm-pr2844-run.txt)
[[ "$previous" == "$root/xllm-pr2844-run."* ]]
[[ -s "$previous/aisbench/warmup_131072_validated.json" && ! -e "$previous/aisbench/formal_131072_validated.json" ]]
grep -Fq 'Tried to allocate 322.00 MiB' "$previous/rank-12.log"
grep -Fq 'deepseek_v41_engram.py(809): _apply_gate' "$previous/rank-12.log"

overlay=$(cat log/active-xllm-mc2-workspace-overlay.txt)
[[ "$overlay" == "$root/xllm-pr2844-mc2-overlay."* && -s "$overlay/mc2-source.sha256" ]]
for job in xllm-smoke-pr2844 xllm-aisbench-pr2844; do
  [[ ! -e "log/$job.before-engram-gate-512.exit" && ! -e "log/$job.before-engram-gate-512.log" ]]
done
for job in xllm-smoke-pr2844 xllm-aisbench-pr2844; do
  mv -- "log/$job.exit" "log/$job.before-engram-gate-512.exit"
  mv -- "log/$job.log" "log/$job.before-engram-gate-512.log"
done

XLLM_MAX_CACHE_SIZE=6442450944 XLLM_ENGRAM_EAGER_GATE_ROWS=512 XLLM_API_ADMISSION_LIMIT=32 \
  XLLM_MC2_PREFILL_TILE_ROWS=512 XLLM_PACKAGE_OVERRIDE="$overlay" \
  nohup bash -c 'if flock -w 30 9; then timeout 21600 bash start-xllm-pr2844.sh; rc=$?; else rc=73; fi; echo "$rc" >log/xllm-smoke-pr2844.exit; exit "$rc"' \
  9>log/xllm-pr2844.lock >log/xllm-smoke-pr2844.log 2>&1 </dev/null &
printf 'xLLM Engram service %s\n' "$!"

XLLM_AISBENCH_PROFILES=131072,262144,32768,65536 XLLM_AISBENCH_CAMPAIGN_SECONDS=10500 \
  nohup bash -c 'if flock -w 30 9; then timeout 21600 bash start-aisbench-pr2844.sh; rc=$?; else rc=73; fi; echo "$rc" >log/xllm-aisbench-pr2844.exit; exit "$rc"' \
  9>log/xllm-aisbench-pr2844.lock >log/xllm-aisbench-pr2844.log 2>&1 </dev/null &
printf 'xLLM Engram AISBench %s\n' "$!"
