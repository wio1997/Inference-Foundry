#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
model=${1:?Model directory is required}
expected_run=${2:-}
deadline=$((SECONDS + 9300))
campaign_args=()
if [[ -n "${XLLM_AISBENCH_PROFILES:-}" ]]; then
  IFS=, read -r -a profiles <<< "$XLLM_AISBENCH_PROFILES"
  campaign_args+=(--profiles "${profiles[@]}")
fi
if [[ -n "${XLLM_AISBENCH_CAMPAIGN_SECONDS:-}" ]]; then
  campaign_args+=(--campaign-seconds "$XLLM_AISBENCH_CAMPAIGN_SECONDS")
fi

while (( SECONDS < deadline )); do
  if [[ -s log/xllm-smoke-pr2844.exit ]]; then
    printf 'Model readiness job exited: %s\n' "$(cat log/xllm-smoke-pr2844.exit)" >&2
    exit 75
  fi
  if [[ -s log/active-xllm-pr2844-run.txt && -f log/reference-images.exit ]]; then
    run=$(cat log/active-xllm-pr2844-run.txt)
    if [[ "$run" == "$root/xllm-pr2844-run."* && ( -z "$expected_run" || "$expected_run" == "$run" ) &&
          -s "$run/smoke-passed" && -s "$run/container.id" && ! -e "$run/aisbench" ]]; then
      status=$(docker inspect --format '{{.State.Running}} {{index .Config.Labels "task18.run"}}' \
        "$(cat "$run/container.id")" 2>/dev/null || true)
      if [[ "$status" == "true task18-xllm-${run##*/}" ]]; then
        exec python3 run_xllm_aisbench.py --run "$run" --model "$model" --reference-tools "$root/aisbench-tools" "${campaign_args[@]}"
      fi
    fi
  fi
  sleep 15
done

printf 'No live, smoke-verified xLLM run became ready for scoring\n' >&2
exit 76
