#!/usr/bin/env bash
set -euo pipefail

: "${XLLM_RUN_DIR:?Writable, private run directory}"
: "${XLLM_TASK_ROOT:?Directory containing the deployment helper}"
# CANN's login shell can prepend its Python directories before this entrypoint.
python_path=${PYTHONPATH:-}
package_root=${XLLM_PACKAGE_DIR:-${python_path%%:*}}
: "${package_root:?Directory containing the packaged xLLM build}"
XLLM_BIN="$package_root/xllm/xllm"
profile=${XLLM_RUNTIME_PROFILE:-pr2844}
[[ "$profile" == pr2844 || "$profile" == current || "$profile" == pr3011 ]]
if [[ ! -x "$XLLM_BIN" || ! -d "$XLLM_RUN_DIR" ]]; then
  printf 'Missing packaged executable or run directory: %s\n' "$XLLM_BIN" >&2
  exit 1
fi
cd -- "$XLLM_RUN_DIR"
if [[ "$profile" == pr2844 ]]; then
  vendor="$package_root/xllm/opp/vendors/custom_xllm_math"
  vendor_marker="$vendor/.xllm_ops_git_head"
  vendor_library="$vendor/op_api/lib/libcust_opapi.so"
  ops_revision=8bd2b014c38fec33ecf14dd33e05e8ad792ec5c8
  if [[ ! -s "$vendor_library" || ! -s "$vendor_marker" || "$(cat "$vendor_marker")" != "$ops_revision" ]]; then
    printf 'Missing or mismatched xLLM vendor package: %s\n' "$vendor" >&2
    exit 1
  fi
  sha256sum "$XLLM_BIN" "$vendor_library" "$vendor_marker" "$XLLM_TASK_ROOT/launch_xllm_pr2844_ranks.sh" > build.sha256
else
  vendor="$package_root/xllm_kernel/ascendc_opp/xllm_kernel"
  vendor_library="$vendor/op_api/lib/libcust_opapi.so"
  [[ -s "$vendor_library" && -s "$package_root/xllm_kernel/_ascendc_opp.py" ]]
  export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
  export XLLM_V41_ENGRAM_SHM_DIR
  XLLM_V41_ENGRAM_SHM_DIR=$(mktemp -d /dev/shm/task18-xllm-engram.XXXXXX)
  sha256sum "$XLLM_BIN" "$vendor_library" "$package_root/xllm_kernel/_ascendc_opp.py" \
    "$XLLM_TASK_ROOT/launch_xllm_pr2844_ranks.sh" > build.sha256
fi

export PYTHONPATH="$package_root${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=512 HCCL_CONNECT_TIMEOUT=600
export OMP_NUM_THREADS=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export GLOG_logtostderr=1
export TRITON_CACHE_DIR="$XLLM_RUN_DIR/cache/triton"
export ASCEND_PROCESS_LOG_PATH="$XLLM_RUN_DIR/ascend-logs"
mkdir -p "$TRITON_CACHE_DIR" "$ASCEND_PROCESS_LOG_PATH"

model="$XLLM_RUN_DIR/model-context"
context_args=(--runtime-profile "$profile")
if [[ -n "${XLLM_ENGRAM_HASH_STATE:-}" ]]; then
  context_args+=(--engram-hash-state "$XLLM_ENGRAM_HASH_STATE")
fi
python3 "$XLLM_TASK_ROOT/prepare_xllm_context.py" /model "$model" "${context_args[@]}"
model_id=Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8
indexer_cache_dtype=int8
enable_graph=true
case "${XLLM_V41_DSPARK_EAGER_TRIAL:-0}:${XLLM_V41_DSPARK_ACL_TRIAL:-0}" in
  0:0) ;;
  1:0)
    [[ "$profile" == current && "${XLLM_SMOKE_NO_DRAFT:-0}" == 0 ]]
    indexer_cache_dtype=auto
    enable_graph=false
    ;;
  0:1)
    [[ "$profile" == current && "${XLLM_SMOKE_NO_DRAFT:-0}" == 0 ]]
    indexer_cache_dtype=auto
    ;;
  *) exit 64 ;;
esac
case "${XLLM_SMOKE_AUTO_INDEXER:-0}" in
  0) ;;
  1)
    [[ "$profile" == current && "${XLLM_SMOKE_NO_DRAFT:-0}" == 1 ]]
    indexer_cache_dtype=auto
    ;;
  *) exit 64 ;;
esac
admission_limit=${XLLM_API_ADMISSION_LIMIT:-16}
if [[ ! "$admission_limit" =~ ^[1-9][0-9]*$ ]]; then
  printf 'XLLM_API_ADMISSION_LIMIT must be a positive integer\n' >&2
  exit 1
fi
rank_pids=()
cleanup() {
  if ((${#rank_pids[@]})); then
    kill -TERM "${rank_pids[@]}" 2>/dev/null || true
    wait "${rank_pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

common=(
  "--model=$model" "--model_id=$model_id" --model_impl=python
  --host=127.0.0.1 --master_node_addr=127.0.0.1:18600
  --worker_memory_master_node_addr=127.0.0.1:18601
  --random_seed=827671776
  --nnodes=16 --dp_size=4 --ep_size=16 --cp_size=1 --communication_backend=hccl
  --max_memory_utilization=0.93 --max_tokens_per_batch=32768
  --max_tokens_per_chunk_for_prefill=8192 --max_seqs_per_batch=16 "--max_concurrent_requests=$admission_limit"
  --block_size=128 --kv_cache_dtype=auto "--indexer_cache_dtype=$indexer_cache_dtype"
  --enable_prefix_cache=true --enable_chunked_prefill=true --enable_swa_bounded_replay=true
  --enable_schedule_overlap=true "--enable_graph=$enable_graph" --enable_mix_batch=false
  --enable_prefill_piecewise_graph=false --enable_engram_host_offload=true
  --npu_kernel_backend=TORCH --enable_flashcomm1=true --enable_fused_mc2=1
)
case "${XLLM_SMOKE_NO_DRAFT:-0}" in
  0) common+=(--speculative_algorithm=dspark "--draft_model=$model" --num_speculative_tokens=4) ;;
  1)
    [[ "$profile" == current ]]
    common+=(--num_speculative_tokens=0)
    ;;
  *) exit 64 ;;
esac
case "${XLLM_SMOKE_LAZY_GRAPH:-0}" in
  0) ;;
  1)
    [[ "$profile" == current && "${XLLM_SMOKE_NO_DRAFT:-0}" == 1 ]]
    common+=(--disable_graph_warmup=true)
    ;;
  *) exit 64 ;;
esac
if [[ "${XLLM_V41_DSPARK_ACL_TRIAL:-0}" == 1 ]]; then
  common+=(--disable_graph_warmup=true)
fi
if [[ "$profile" == current ]]; then
  current=()
  for flag in "${common[@]}"; do
    case "$flag" in
      --enable_swa_bounded_replay=*|--enable_engram_host_offload=*) ;;
      *) current+=("$flag") ;;
    esac
  done
  common=("${current[@]}")
elif [[ "$profile" == pr3011 ]]; then
  common+=(--enable_mega_moe=true)
fi
if [[ -n "${XLLM_MAX_CACHE_SIZE:-}" ]]; then
  if [[ ! "$XLLM_MAX_CACHE_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    printf 'XLLM_MAX_CACHE_SIZE must be a positive byte count\n' >&2
    exit 1
  fi
  common+=("--max_cache_size=$XLLM_MAX_CACHE_SIZE")
fi

for rank in $(seq 0 15); do
  port=$((18518 + rank))
  {
    printf 'ASCEND_RT_VISIBLE_DEVICES=%q ' "$rank"
    printf '%q ' "$XLLM_BIN" "${common[@]}" "--node_rank=$rank" "--port=$port"
    printf '\n'
  } > "rank-${rank}.argv"
  ASCEND_RT_VISIBLE_DEVICES=$rank "$XLLM_BIN" "${common[@]}" \
    "--node_rank=$rank" "--port=$port" > "rank-${rank}.log" 2>&1 &
  rank_pids+=("$!")
done

wait -n "${rank_pids[@]}"
