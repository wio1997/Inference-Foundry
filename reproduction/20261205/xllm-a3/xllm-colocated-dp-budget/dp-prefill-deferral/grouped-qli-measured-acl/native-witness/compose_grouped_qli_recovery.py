"""Mount a verified grouped-QLI build in the measured xLLM scoring recipe."""

import argparse
import hashlib
from pathlib import Path


BASE_SHA256 = "adf7eeef60c553d339502ea45bbd7a38f900b454249c6ab97b9757afdeac79d3"


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one measured launch anchor: {old.strip()}")
    return source.replace(old, new, 1)


def compose(raw):
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Expected the scoring runner used for the recovered 64K and longer runs")
    source = raw.decode()
    source = replace(source, 'python_overlays=()\n', '''python_overlays=()
rank_launcher="$driver/launch_xllm_pr2844_ranks.sh"
grouped_runtime=${TASK18_XLLM_GROUPED_QLI_RUNTIME:-}
if [[ -n "$grouped_runtime" ]]; then
  grouped_runtime=$(realpath -- "$grouped_runtime")
  [[ "$acl_trial" == 1 && "$local_acl_bench" == 1 && -z "$selected_prefill" && -z "$csa2_query_tile_overlay" ]]
  [[ "$grouped_runtime" == "$root/"* ]]
  (cd "$grouped_runtime" && sha256sum --check --quiet runtime.sha256)
  current_engine=9a2913e8e063a2e3e242ec9c6b0420628ed1e9334188fc426fa91da99fdea4dc
  current_csa2=1dca0dc37ab7c2a215e828367cc369fa41dd8bedd82db75191e6108f946fbf3b
  printf '%s  %s\\n' "$current_engine" "$package/xllm/xllm" \\
      "$current_csa2" "$package/xllm/python/attention/csa2_attention.py" | sha256sum --check --quiet
  rank_launcher="$grouped_runtime/grouped-launch.sh"
  python_overlays+=(
    -v "$grouped_runtime:$grouped_runtime:ro"
    -v "$grouped_runtime/xllm:$package/xllm/xllm:ro"
    -v "$grouped_runtime/csa2_attention.py:$package/xllm/python/attention/csa2_attention.py:ro"
  )
  case "${TASK18_XLLM_GROUPED_QLI_ARM:?Choose auto or int8}" in
    auto) ;;
    int8)
      python_overlays+=(
        -e "XLLM_V41_NATIVE_ATTENTION_BINDING=$grouped_runtime/native-build/task18_xllm_v41_attention.so"
        -e XLLM_V41_NATIVE_QLI_WITNESS=1
      )
      ;;
    *) exit 64 ;;
  esac
fi
''')
    source = replace(source, '-v "$driver/launch_xllm_pr2844_ranks.sh:$root/launch_xllm_pr2844_ranks.sh:ro"',
                     '-v "$rank_launcher:$root/launch_xllm_pr2844_ranks.sh:ro"')
    source = replace(source, '  pointer="log/active-xllm-v41-$trial_profile-trial.txt"\n', '''  pointer="log/active-xllm-v41-$trial_profile-trial.txt"
  if [[ -n "$grouped_runtime" ]]; then
    pointer="log/active-xllm-grouped-qli-$TASK18_XLLM_GROUPED_QLI_ARM.txt"
  fi
''')
    return source + '''
if [[ -n "$grouped_runtime" ]]; then
  witness_engine=$(sha256sum "$grouped_runtime/xllm" | cut -d ' ' -f 1)
  python3 -B "$grouped_runtime/verify_grouped_qli_run.py" "$run" "$TASK18_XLLM_GROUPED_QLI_ARM" "$witness_engine" \\
    >"$run/grouped-qli-witness.json.next"
  mv -f -- "$run/grouped-qli-witness.json.next" "$run/grouped-qli-witness.json"
fi
'''


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("measured_runner", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as out:
        out.write(compose(args.measured_runner.read_bytes()))
