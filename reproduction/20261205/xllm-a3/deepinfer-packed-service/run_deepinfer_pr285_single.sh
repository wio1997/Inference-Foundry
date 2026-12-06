#!/usr/bin/env bash
set -euo pipefail

launcher_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -- "${TASK18_DEEPINFER_TASK_ROOT:-$launcher_dir}")
cd -- "$root"
model=$(realpath -- "${1:?Pinned W8A8 checkpoint directory is required}")
pool=$(realpath -- "${2:?Shared device lock directory is required}")
mode=${3:-formal}
[[ "$mode" == formal || "$mode" == smoke || "$mode" == quality ]]
phase_seconds=${TASK18_DEEPINFER_PHASE_SECONDS:-1200}
[[ "$phase_seconds" =~ ^[1-9][0-9]*$ ]]
profile_args=()
profiles=${TASK18_DEEPINFER_RETRY_PROFILES:-}
if [[ -n "$profiles" ]]; then
  [[ "$mode" == formal ]]
  read -r -a lengths <<<"$profiles"
  (("${#lengths[@]}" > 0))
  for length in "${lengths[@]}"; do
    [[ "$length" =~ ^(32768|65536|131072|262144)$ ]]
  done
  profile_args=(--profiles "${lengths[@]}")
fi
capacity_input=${TASK18_DEEPINFER_CAPACITY_INPUT:-}
probe_args=()
if [[ -n "$capacity_input" ]]; then
  [[ "$mode" == smoke && -s "$capacity_input" ]]
  probe_args=(--capacity-input "$capacity_input")
fi
work="$root/deepinfer-pr285"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
host_marker="$work/host-runtime-ready.txt"
wv_layout=${DEEPINFER_910C_CPU_WV_LAYOUT:-0}
moe_layout=${DEEPINFER_910C_CPU_MOE_LAYOUT:-0}
if [[ "$wv_layout" == 1 && -z "${DEEPINFER_910C_CPU_MOE_LAYOUT+x}" && -s "$work/moe-device-verified.sha256" ]]; then
  sha256sum -c "$work/moe-device-verified.sha256"
  moe_layout=1
fi
[[ "$wv_layout" == 0 || "$wv_layout" == 1 ]]
[[ "$moe_layout" == 0 || "$moe_layout" == 1 ]]
if [[ "$wv_layout" == 1 ]]; then
  host_marker="$work/host-runtime-wv-layout-ready.txt"
fi
if [[ "$moe_layout" == 1 ]]; then
  [[ "$wv_layout" == 1 ]]
  host_marker="$work/host-runtime-moe-layout-ready.txt"
fi
gpu_memory_utilization=${TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION:-}
if [[ -z "$gpu_memory_utilization" ]]; then
  if [[ "$moe_layout" == 1 && -s "$work/kv-utilization-verified.txt" ]]; then
    read -r gpu_memory_utilization <"$work/kv-utilization-verified.txt"
  else
    gpu_memory_utilization=0.93
  fi
fi
[[ "$gpu_memory_utilization" =~ ^(0\.[0-9]+|1(\.0+)?)$ ]]
host_runtime=$(cat "$host_marker")
flashmla=$(cat "$work/flashmla-runtime-ready.txt")
python_deps=$(cat "$work/python-deps-ready.txt")
provider=$(cat log/active-deepinfer-pr285-provider-binding-build.txt)
[[ "$host_runtime" == "$work/host-runtime."* && -s "$host_runtime/cpu-import.json" ]]
[[ "$flashmla" == "$work/flashmla-runtime."* && -s "$flashmla/flash_mla/flash_mla_interface.py" ]]
[[ "$python_deps" == "$work/python-deps."* && -s "$python_deps/tile_kernels/__init__.py" ]]
[[ "$provider" == "$work/operator-build."* && -s "$provider/provider-abi-registration.json" ]]
sha256sum -c "$provider/operator-archives.sha256"
prefill_overlay=${TASK18_DEEPINFER_PREFILL_OVERLAY:-}
prefill_mount=()
if [[ -n "$prefill_overlay" ]]; then
  prefill_overlay=$(realpath -- "$prefill_overlay")
  prefill_target=deepinfer/ascend_910c/ops/attention_prefill.py
  [[ "$prefill_overlay" == "$root/"* && ( "$mode" == formal || "$mode" == quality ) ]]
  [[ $(sha256sum "$host_runtime/source/$prefill_target" | cut -d ' ' -f 1) == 16d67f98e5f2de5b56ee5942ac1ea8c34809760f71081f68afff32abd2d6b662 ]]
  prefill_sha=$(sha256sum "$prefill_overlay" | cut -d ' ' -f 1)
  case "$prefill_sha" in
    78873115d4cf70fb4fe5c3aefdbfdd11971c20f5c18534542e1791d4f7b75a35) prefill_variant=normalize-once ;;
    2cd0f6d0341ea8aad8cd31c8e878c1b8376da7a06e05c789699ab5dc08157e4b) prefill_variant=normalize-once-head32 ;;
    ae73d9ad23d15b5340afec9e01ba130cfab33b5c3d446bb31c5f874672936def) prefill_variant=online-softmax-head32 ;;
    *) printf 'Unverified DeepInfer Prefill overlay\n' >&2; exit 64 ;;
  esac
  prefill_mount=(-v "$prefill_overlay:/deepinfer-source/$prefill_target:ro"
    -e "DEEPINFER_TASK18_PREFILL_VARIANT=$prefill_variant")
fi

packed_overlay=${TASK18_DEEPINFER_PACKED_PREFILL_DIR:-}
packed_mount=()
if [[ -n "$packed_overlay" ]]; then
  packed_overlay=$(realpath -- "$packed_overlay")
  [[ "$packed_overlay" == "$launcher_dir" && -z "$prefill_overlay" ]]
  packed_backend=deepinfer/model_executor/layers/attention_backend.py
  packed_ops=deepinfer/ascend_910c/ops/attention_prefill_packed.py
  printf '%s  %s
' c004359ce87b873facb6d6c7e90f566c42cbc05668176546ceee5db4b6f4e8dd "$host_runtime/source/$packed_backend" | sha256sum --check --quiet
  (
    cd "$packed_overlay"
    sha256sum --check --quiet packed-overlay.sha256
  )
  packed_mount=(
    -v "$packed_overlay/attention_backend.py:/deepinfer-source/$packed_backend:ro"
    -v "$packed_overlay/attention_prefill_packed.py:/deepinfer-source/$packed_ops:ro"
    -e DEEPINFER_TASK18_PACKED_PREFILL=1
    -e "DEEPINFER_TASK18_PACKED_PREFILL_AUDIT=${TASK18_DEEPINFER_PACKED_PREFILL_AUDIT:-0}"
  )
  prefill_variant=packed-dense
fi

forward_overlay=${TASK18_DEEPINFER_FORWARD_MODE_OVERLAY:-}
forward_mount=()
run_pointer=log/active-deepinfer-pr285-single.txt
if [[ "$mode" == quality ]]; then
  run_pointer=log/active-deepinfer-pr285-quality.txt
fi
benchmark_runner="$launcher_dir/run_xllm_aisbench.py"
if [[ -n "$forward_overlay" ]]; then
  forward_overlay=$(realpath -- "$forward_overlay")
  forward_target=deepinfer/worker/worker.py
  [[ "$forward_overlay" == "$root/"* && "$mode" == formal && "$profiles" == 32768 && -z "$prefill_overlay" ]]
  [[ $(sha256sum "$host_runtime/source/$forward_target" | cut -d ' ' -f 1) == ad32e595d9ab289dff1a7709136431ac60dae709e9e5123ae42eb0ebf7c30cbb ]]
  [[ $(sha256sum "$forward_overlay" | cut -d ' ' -f 1) == 9f16e980a4e1d2cb9f7f0671d7db581c964d402fc237a707d6a1d7b0e076ac22 ]]
  forward_mount=(-v "$forward_overlay:/deepinfer-source/$forward_target:ro" -e DEEPINFER_TASK18_FORWARD_MODE=1)
  run_pointer=log/active-deepinfer-pr285-forward-mode.txt
fi
yoco_keep_tokens=${TASK18_DEEPINFER_YOCO_KEEP_TOKENS:-}
yoco_env=()
if [[ -n "$yoco_keep_tokens" ]]; then
  [[ "$yoco_keep_tokens" =~ ^[1-9][0-9]*$ && "$mode" == formal && "$profiles" == 32768 ]]
  [[ -z "$prefill_overlay" && -z "$forward_overlay" ]]
  yoco_env=(-e DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact -e "DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=$yoco_keep_tokens")
  run_pointer=log/active-deepinfer-pr285-yoco-compact.txt
fi
test -s "$benchmark_runner"

out=$(mktemp -d "$work/single-run.XXXXXX")
printf '%s\n' "$gpu_memory_utilization" >"$out/gpu-memory-utilization.txt"
if [[ -n "$packed_overlay" ]]; then
  cp "$packed_overlay/packed-overlay.sha256" "$out/packed-overlay.sha256"
fi
if [[ -n "$prefill_overlay" ]]; then
  sha256sum "$prefill_overlay" >"$out/prefill-overlay.sha256"
fi
if [[ -n "$forward_overlay" ]]; then
  sha256sum "$forward_overlay" >"$out/forward-mode-overlay.sha256"
fi
if [[ -n "${TASK18_DEEPINFER_SEED_RUN:-}" ]]; then
  [[ "$mode" == formal ]]
  seed=$(realpath -- "$TASK18_DEEPINFER_SEED_RUN")
  [[ "$seed" == "$work/single-run."* && -s "$seed/aisbench/measurement_scope.json" ]]
  [[ -s "$seed/container.id" ]]
  [[ $(docker inspect --format '{{.State.Running}}' "$(cat "$seed/container.id")" 2>/dev/null || true) != true ]]
  ionice -c 3 nice -n 15 python3 "$root/seed_deepinfer_triton_cache.py" "$seed" "$model" "$out" "$image" "$gpu_memory_utilization"
fi
printf '%s\n' "$out" >"$run_pointer"
source "$root/acquire_910c_node.sh"
device_wait=${TASK18_DEEPINFER_DEVICE_WAIT_SECONDS:-2700}
TASK18_MAX_IDLE_HBM_MIB=${TASK18_MAX_IDLE_HBM_MIB:-16384} acquire_910c_node "$pool" "$out/npu-before.txt" "$device_wait"
for port in 18538 18640 18641 18642 18643; do
  [[ -z $(ss -Hl "sport = :$port") ]]
done

name="task18-deepinfer285-${out##*.}"
cleanup() {
  if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
    docker stop --time 45 "$name" >/dev/null 2>&1 || true
    docker logs "$name" >"$out/docker-final.log" 2>&1 || true
    docker rm "$name" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM

docker run -d --name "$name" --label task=TASK-18 --label "task18.run=$name" \
  --runtime ascend --network host --ipc host --memory 1500g --ulimit memlock=-1 \
  --cap-add IPC_LOCK --security-opt seccomp=unconfined \
  -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT=18690 -e DEEPINFER_USE_NEXTN_DECODE=4 \
  -e "DEEPINFER_910C_CPU_WV_LAYOUT=$wv_layout" -e "DEEPINFER_910C_CPU_MOE_LAYOUT=$moe_layout" \
  -e "TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=$gpu_memory_utilization" \
  -e "TASK18_DEEPINFER_PHASE_SECONDS=$phase_seconds" \
  -e DEEPINFER_ENABLE_MTP_VARLEN=0 -e VLLM_BATCH_INVARIANT=0 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TRITON_CACHE_DIR=/run-task/triton -e ASCEND_PROCESS_LOG_PATH=/run-task/ascend \
  -e PYTHONPATH=/provider:/deepinfer-source:/flashmla:/python-deps:/benchmark-adapter \
  -v "$host_runtime/source:/deepinfer-source:ro" -v "$flashmla:/flashmla:ro" -v "$provider:/provider:ro" \
  "${prefill_mount[@]}" "${packed_mount[@]}" "${forward_mount[@]}" "${yoco_env[@]}" \
  -v "$python_deps:/python-deps:ro" -v "$work/benchmark-adapter:/benchmark-adapter:ro" \
  -v "$out:/run-task" -v "$model:/model:ro" \
  -w /deepinfer-source --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann-9.2.1/set_env.sh
    source /deepinfer-source/deploy/ascend_910c/performance.env
    vendor=/provider/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
    torch_npu_lib=$(python3 -c "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec(\"torch_npu\").origin).parent / \"lib\")")
    test -r "$torch_npu_lib/libtorch_npu.so"
    export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$vendor/op_api/lib:$torch_npu_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    mkdir -p /run-task/triton /run-task/ascend
    exec python3 -u /benchmark-adapter/task18_deepinfer_pr285.py --model /model \
      --ep 16 --cp 4 --max-num-seqs 4 --max-num-batched-tokens 8192 --max-model-len 270336 \
      --gpu-memory-utilization "$TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION" \
      --request-timeout "$TASK18_DEEPINFER_PHASE_SECONDS"
  ' >"$out/container.id"
docker logs -f "$name" >"$out/engine.log" 2>&1 &

deadline=$((SECONDS + 4500))
until curl -fsS --noproxy '*' --max-time 5 http://127.0.0.1:18538/v1/models >"$out/models.json.next" 2>/dev/null; do
  [[ $(docker inspect --format '{{.State.Running}}' "$name") == true && $SECONDS -lt $deadline ]] || exit 76
  if grep -q '^torch.OutOfMemoryError:' "$out/engine.log" 2>/dev/null; then
    printf 'A DeepInfer model-loading worker exited on an NPU allocation failure\n' >&2
    exit 78
  fi
  sleep 15
done
mv -- "$out/models.json.next" "$out/models.json"
python3 "$work/benchmark-adapter/verify_dp_smoke.py" http://127.0.0.1:18538/v1/completions "$out/prefill-smoke.json" "${probe_args[@]}"
date -Iseconds >"$out/smoke-passed"
[[ "$mode" != smoke ]] || exit 0
if [[ "$mode" == quality ]]; then
  docker exec -i "$name" python3 - "${prefill_variant:-stock}" < "$launcher_dir/probe_deepinfer_head32_quality.py" > "$out/quality.json.next"
  mv -f -- "$out/quality.json.next" "$out/quality.json"
  exit 0
fi
python3 "$benchmark_runner" --task-root "$root" --engine deepinfer --deepinfer-revision pr285 \
  --run "$out" --model "$model" --reference-tools "$root/aisbench-tools" --campaign-seconds 10500 \
  --phase-seconds "$phase_seconds" "${profile_args[@]}"
