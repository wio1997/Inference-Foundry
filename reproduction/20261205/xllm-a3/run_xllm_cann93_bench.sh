#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
model=$(realpath -- "${1:?Pinned W8A8 checkpoint directory is required}")
pool=$(realpath -- "${2:?Fleet device lock directory is required}")
benchmark_lock=${3:?Shared AISBench lock is required}
shift 3
runtime_profile=${XLLM_RUNTIME_PROFILE:-pr2844}
[[ "$runtime_profile" == pr2844 || "$runtime_profile" == current || "$runtime_profile" == pr3011 ]]
local_smoke_stage=${TASK18_XLLM_LOCAL_SMOKE_STAGE:-}
[[ -z "$local_smoke_stage" || "$runtime_profile" == current ]]
smoke_no_draft=${TASK18_XLLM_SMOKE_NO_DRAFT:-0}
[[ "$smoke_no_draft" == 0 || ( "$smoke_no_draft" == 1 && -n "$local_smoke_stage" ) ]]
smoke_auto_indexer=${TASK18_XLLM_SMOKE_AUTO_INDEXER:-0}
[[ "$smoke_auto_indexer" == 0 || ( "$smoke_auto_indexer" == 1 && "$smoke_no_draft" == 1 ) ]]
smoke_lazy_graph=${TASK18_XLLM_SMOKE_LAZY_GRAPH:-0}
[[ "$smoke_lazy_graph" == 0 || ( "$smoke_lazy_graph" == 1 && "$smoke_no_draft" == 1 ) ]]
trial_stage=${TASK18_XLLM_EAGER_TRIAL_STAGE:-${TASK18_XLLM_ACL_TRIAL_STAGE:-}}
eager_trial=0
acl_trial=0
if [[ -n "$trial_stage" ]]; then
  trial_stage=$(realpath -- "$trial_stage")
  [[ -n "$local_smoke_stage" && "$smoke_no_draft" == 0 ]]
  if [[ "$trial_stage" == "$root/log/v41-eager-candidate."* && -z "${TASK18_XLLM_ACL_TRIAL_STAGE:-}" ]]; then
    eager_trial=1
  elif [[ "$trial_stage" == "$root/log/v41-acl-candidate."* && -z "${TASK18_XLLM_EAGER_TRIAL_STAGE:-}" ]]; then
    acl_trial=1
  else
    exit 64
  fi
fi
engram_hash_state=${TASK18_XLLM_ENGRAM_HASH_STATE:-}
if [[ -n "$engram_hash_state" ]]; then
  engram_hash_state=$(realpath -- "$engram_hash_state")
  [[ "$runtime_profile" == current && "$engram_hash_state" == "$root/"* && -s "$engram_hash_state" ]]
fi
[[ -z "$trial_stage" || -n "$engram_hash_state" ]]
projection_overlay=${TASK18_XLLM_PROJECTION_OVERLAY:-}
if [[ -n "$projection_overlay" ]]; then
  projection_overlay=$(realpath -- "$projection_overlay")
  [[ -n "$local_smoke_stage" && "$projection_overlay" == "$root/"* && -s "$projection_overlay" ]]
fi
initializer_overlay=${TASK18_XLLM_OPTIONAL_TILELANG_OVERLAY:-}
if [[ -n "$initializer_overlay" ]]; then
  initializer_overlay=$(realpath -- "$initializer_overlay")
  [[ -n "$local_smoke_stage" && "$initializer_overlay" == "$root/"* && -s "$initializer_overlay" ]]
fi
engram_lock_overlay=${TASK18_XLLM_ENGRAM_LOCK_OVERLAY:-}
if [[ -n "$engram_lock_overlay" ]]; then
  engram_lock_overlay=$(realpath -- "$engram_lock_overlay")
  [[ -n "$local_smoke_stage" && "$engram_lock_overlay" == "$root/"* && -s "$engram_lock_overlay" ]]
fi
pr3011_engram_overlay=${TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY:-}
if [[ -n "$pr3011_engram_overlay" ]]; then
  pr3011_engram_overlay=$(realpath -- "$pr3011_engram_overlay")
  [[ "$runtime_profile" == pr3011 && "$pr3011_engram_overlay" == "$root/"* && -s "$pr3011_engram_overlay" ]]
fi
pr3011_mega_moe_overlay=${TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY:-}
if [[ -n "$pr3011_mega_moe_overlay" ]]; then
  pr3011_mega_moe_overlay=$(realpath -- "$pr3011_mega_moe_overlay")
  [[ "$runtime_profile" == pr3011 && "$pr3011_mega_moe_overlay" == "$root/"* && -s "$pr3011_mega_moe_overlay" ]]
  [[ -n "$pr3011_engram_overlay" ]]
  pr3011_mega_moe_client="$(dirname -- "$pr3011_mega_moe_overlay")/run_xllm_aisbench.py"
  [[ -s "$pr3011_mega_moe_client" ]]
fi
pr3011_triton_seed=${TASK18_XLLM_PR3011_TRITON_SEED:-}
if [[ -n "$pr3011_triton_seed" ]]; then
  pr3011_triton_seed=$(realpath -- "$pr3011_triton_seed")
  [[ "$runtime_profile" == pr3011 && "$pr3011_triton_seed" == "$root/"* && -n "$pr3011_engram_overlay" ]]
fi
pr3011_mc2_launcher=${TASK18_XLLM_PR3011_MC2_LAUNCHER:-}
if [[ -n "$pr3011_mc2_launcher" ]]; then
  pr3011_mc2_launcher=$(realpath -- "$pr3011_mc2_launcher")
  [[ "$runtime_profile" == pr3011 && "$pr3011_mc2_launcher" == "$root/pr3011-cold-tier."* && -s "$pr3011_mc2_launcher" ]]
  [[ -z "$pr3011_mega_moe_overlay" ]]
  pr3011_mc2_client="$(dirname -- "$pr3011_mc2_launcher")/run_xllm_aisbench.py"
  [[ -s "$pr3011_mc2_client" ]]
fi
pr3011_mc2_prefill_model=${TASK18_XLLM_PR3011_MC2_PREFILL_MODEL:-}
if [[ -n "$pr3011_mc2_prefill_model" ]]; then
  pr3011_mc2_prefill_model=$(realpath -- "$pr3011_mc2_prefill_model")
  [[ -n "$pr3011_mc2_launcher" && "$pr3011_mc2_prefill_model" == "$root/pr3011-cold-tier."* && -s "$pr3011_mc2_prefill_model" ]]
fi
csa2_query_tile_overlay=${TASK18_XLLM_CSA2_QUERY_TILE_OVERLAY:-}
if [[ -n "$csa2_query_tile_overlay" ]]; then
  csa2_query_tile_overlay=$(realpath -- "$csa2_query_tile_overlay")
  [[ "$smoke_no_draft" == 1 && "$csa2_query_tile_overlay" == "$root/"* && -s "$csa2_query_tile_overlay" ]]
fi
selected_prefill=${TASK18_XLLM_SELECTED_KEY_PREFILL_OVERLAY:-}
if [[ -n "$selected_prefill" ]]; then
  selected_prefill=$(realpath -- "$selected_prefill")
  [[ "$acl_trial" == 1 && "$selected_prefill" == "$trial_stage/selected-prefill-driver/"* ]]
  selected_inputs="$trial_stage/selected-prefill-driver/formal_input_262144.jsonl"
  [[ $(sha256sum "$selected_inputs" | cut -d ' ' -f 1) == 96800fc0904f5bee2cd90bd9f9ae9ad934123eeef616c52a0b2cd303a67becaf ]]
fi
local_acl_bench=${TASK18_XLLM_LOCAL_ACL_BENCH:-0}
[[ "$local_acl_bench" == 0 || ( "$local_acl_bench" == 1 && "$acl_trial" == 1 && -z "$selected_prefill" ) ]]
if [[ "$local_acl_bench" == 1 ]]; then
  [[ $(cat "$root/log/data-contract.exit") == 0 && $(wc -l < "$root/log/datasets-verified.tsv") == 8 ]]
  [[ $(docker image inspect --format '{{.Architecture}}' sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76) == arm64 ]]
fi
profiles=("$@")
if ((${#profiles[@]} == 0)); then
  if [[ "$runtime_profile" != pr2844 ]]; then
    profiles=(32768 65536 131072 262144)
  else
    profiles=(262144 32768 65536 131072)
  fi
fi
for profile in "${profiles[@]}"; do
  [[ "$profile" =~ ^(32768|65536|131072|262144)$ ]] || exit 64
done
pr3011_run_stage=${TASK18_XLLM_PR3011_RUN_STAGE:-}
if [[ -n "$pr3011_run_stage" ]]; then
  pr3011_run_stage=$(realpath -- "$pr3011_run_stage")
  [[ "$runtime_profile" == pr3011 && "$pr3011_run_stage" == "$root/pr3011-cold-tier."* && -d "$pr3011_run_stage" ]]
  [[ ! -e "$pr3011_run_stage/run.path" ]]
fi
pr3011_warmup_client=${TASK18_XLLM_PR3011_WARMUP_CLIENT:-}
if [[ -n "$pr3011_warmup_client" ]]; then
  pr3011_warmup_client=$(realpath -- "$pr3011_warmup_client")
  [[ -n "$pr3011_run_stage" && "$pr3011_warmup_client" == "$pr3011_run_stage/"* && -s "$pr3011_warmup_client" ]]
  [[ ${#profiles[@]} == 1 && -z "$pr3011_triton_seed" ]]
fi
kv_cache_budget=6442450944
if [[ ${TASK18_XLLM_PR3011_KV_HEADROOM:-0} == 1 ]]; then
  [[ -n "$pr3011_run_stage" && ${#profiles[@]} == 1 && "${profiles[0]}" =~ ^(131072|262144)$ ]]
  kv_cache_budget=5905580032
fi
if [[ "$runtime_profile" == current ]]; then
  build_phase=xllm-a3-current-package-received
elif [[ "$runtime_profile" == pr2844 ]]; then
  build_phase=${TASK18_XLLM_BUILD_PHASE:-xllm-cann93-device-build}
  [[ "$build_phase" == xllm-cann93-device-build || "$build_phase" == xllm-cann93-device-resume ]]
fi

deadline=$((SECONDS + 120000))
if [[ "$runtime_profile" == pr3011 ]]; then
  [[ $(cat log/data-contract.exit) == 0 && $(wc -l < log/datasets-verified.tsv) == 8 ]]
  [[ $(docker image inspect --format '{{.Architecture}}' sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76) == arm64 ]]
  quality_probe="$root/probe_deepinfer_head32_quality.py"
  [[ -s "$quality_probe" && -f "$quality_probe" ]]
elif [[ -z "$local_smoke_stage" ]]; then
  for phase in "$build_phase" deepinfer-pr285-single-wv-layout-retry sglang-two-donor-formal-wv-layout-retry; do
    until [[ -s "log/$phase.exit" ]]; do
      ((SECONDS < deadline)) || exit 75
      sleep 45
    done
  done
  [[ $(cat "log/$build_phase.exit") == 0 ]]
  [[ $(wc -l < log/datasets-verified.tsv) == 8 ]]
fi

legacy_env=()
if [[ -n "$local_smoke_stage" ]]; then
  staged=$(realpath -- "$local_smoke_stage")
  [[ "$staged" == "$root" ]]
  image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
  if [[ -n "$trial_stage" ]]; then
    [[ $(cat "$trial_stage/build.exit") == 0 ]]
    candidate="$trial_stage/source"
    package=$(realpath -- "$(cat "$trial_stage/package-ready.txt")")
    [[ "$package" == "$candidate/build/lib.linux-aarch64-"* ]]
    [[ $(sha256sum "$package/xllm/xllm" | cut -d ' ' -f 1) == "$(cat "$trial_stage/engine.sha256")" ]]
    [[ $(git -C "$candidate" rev-parse HEAD) == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
    legacy_env=(-e XLLM_PREPARE_OPTIONAL_TILELANG=0)
  elif [[ -s "$staged/log/relay-verified.txt" ]]; then
    received="$staged/runtime-pkg"
    [[ $(cat "$staged/image/image-ready.txt") == "$image" && $(cat "$received/image-id.txt") == "$image" ]]
    [[ $(cat "$received/source-head.txt") == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
    package="$received/package"
    (cd "$package" && sha256sum -c --quiet "$received/package-files.sha256")
    candidate="$package"
  else
    [[ $(cat "$staged/current-native-build.exit") == 0 && $(cat "$staged/current-runtime-cpu.exit") == 0 ]]
    candidate="$staged/source-input/source"
    [[ $(git -C "$candidate" rev-parse HEAD) == 2437a395e2840fe7bed127babf34f5817d3fe5d6 ]]
    package=$(realpath -- "$(cat "$staged/source-input/package-ready.txt")")
    [[ "$package" == "$candidate/build/lib.linux-aarch64-"* ]]
    sha256sum -c "$staged/source-input/current-build.sha256"
  fi
elif [[ "$runtime_profile" == pr3011 ]]; then
  image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
  staged="$root/reference-images/xllm-a3-pr3011"
  [[ $(cat "$staged/image-id.txt") == "$image" ]]
  [[ $(cat "$staged/source-head.txt") == 583d5e69182c2958107360246f6301bc94045c0d ]]
  [[ $(cat "$staged/source-tree.txt") == 874c35959cdcfbf8c838a9739dd833414cf5948b ]]
  package="$staged/package"
  candidate="$package"
  (cd "$package" && sha256sum --strict --quiet -c ../package-files.sha256)
elif [[ "$runtime_profile" == current ]]; then
  registry="$root/reference-images/xllm-official-a3-current"
  image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
  image_stage=$(cat log/active-xllm-a3-current-image.txt)
  until [[ -s "$image_stage/image-importer.exit" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 45
  done
  [[ $(cat "$image_stage/image-importer.exit") == 0 && $(cat "$image_stage/image-ready.txt") == "$image" ]]
  source_stage=$(cat log/xllm-a3-current-source-resolution.path)
  candidate="$source_stage/source"
  staged=$(cat "$registry/peer-package-ready.txt")
  [[ "$source_stage" == "$root/xllm-a3-current-archive."* && "$staged" == "$registry/peer-package."* ]]
  [[ $(cat "$staged/image-id.txt") == "$image" && $(cat "$staged/source-head.txt") == "$(git -C "$candidate" rev-parse HEAD)" ]]
  [[ $(cat "$staged/overlay-sha256.txt") == "$(sha256sum "$source_stage/applied-overlay.patch" | cut -d ' ' -f 1)" ]]
  package="$staged/package"
  ( cd -- "$package" && sha256sum -c --quiet "$staged/package-files.sha256" )
else
  registry="$root/reference-images/xllm-official-a3-cann9.3"
  image=sha256:034b1c5d5469c89677ab8540134ba3a101fca05f2839e27748e57ee6bddcd4aa
  candidate=$(cat "$registry/source-staged.txt")
  package=$(cat "$registry/package-ready.txt")
  [[ "$candidate" == "$root/xllm-a3-cann93-source."* && "$package" == "$candidate/build/lib.linux-aarch64-"* ]]
  sha256sum -c "$candidate/cann93-build.sha256"
  source_record="$package/xllm/python/models/deepseek_v41.py"
  [[ $(sha256sum "$source_record" | cut -d ' ' -f 1) == $(cut -d ' ' -f 1 "$candidate/replay-hc-source.sha256") ]]
  legacy_env=(-e XLLM_MC2_PREFILL_TILE_ROWS=512 -e XLLM_V41_REPLAY_HC_ROWS=2048)
fi
[[ -x "$package/xllm/xllm" && -s "$package/xllm/python/models/deepseek_v41.py" ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
python_overlays=()
if [[ -n "$pr3011_mc2_launcher" ]]; then
  python_overlays+=(-v "$pr3011_mc2_launcher:$root/launch_xllm_pr2844_ranks.sh:ro" -e XLLM_PR3011_MOE_BACKEND=mc2)
fi
if [[ -n "$pr3011_mc2_prefill_model" ]]; then
  mc2_model="$package/xllm/python/models/deepseek_v4.py"
  [[ $(sha256sum "$mc2_model" | cut -d ' ' -f 1) == 6566c8c08637baa94f0ee5d0b8d4c8f3d0d6dd0d7b00c47f2ba434572385ad06 ]]
  python_overlays+=(-v "$pr3011_mc2_prefill_model:$mc2_model:ro")
fi
if [[ -n "$projection_overlay" ]]; then
  projection_model="$package/xllm/python/models/deepseek_v41.py"
  baseline=$(sha256sum "$projection_model" | cut -d ' ' -f 1)
  [[ "$baseline" == 747bedd1bd9eacebd1cf3c2c51e96552b1b374d08e32c3c4cd1f2bc4988eec5e ]]
  python_overlays+=(-v "$projection_overlay:$projection_model:ro")
fi
if [[ -n "$initializer_overlay" ]]; then
  initializer="$package/xllm/python/__init__.py"
  baseline=$(sha256sum "$initializer" | cut -d ' ' -f 1)
  [[ "$baseline" == 6deccc7de8707a974595f7bcb8bec3a371fcb19a270e67786f3e6635d7f7219f ]]
  [[ $(sha256sum "$initializer_overlay" | cut -d ' ' -f 1) == e9d201ec35315eb5361fca8d42b7cf5047691931e2d2dfd4c77e1a2b4468fb36 ]]
  python_overlays+=(-v "$initializer_overlay:$initializer:ro" -e XLLM_PREPARE_OPTIONAL_TILELANG=0)
fi
if [[ -n "$engram_lock_overlay" ]]; then
  engram_loader="$package/xllm/python/models/deepseek_v41_engram_uva.py"
  [[ $(sha256sum "$engram_loader" | cut -d ' ' -f 1) == 79fd5485c39d384d556f72fb2728b64d68d1971c81f97ac79e800b6f8ad21305 ]]
  [[ $(sha256sum "$engram_lock_overlay" | cut -d ' ' -f 1) == 182edbbf979c58d66b1549664ede67b0073ed5d4ccc36e778a043d293df63fbb ]]
  python_overlays+=(-v "$engram_lock_overlay:$engram_loader:ro")
fi
if [[ -n "$pr3011_engram_overlay" ]]; then
  engram_gate="$package/xllm/python/models/deepseek_v41_engram.py"
  [[ $(sha256sum "$engram_gate" | cut -d ' ' -f 1) == de9f867706ac47b6912bf6ccaff88247124095d44afd050b6d2d6c58f10c8c58 ]]
  python_overlays+=(-v "$pr3011_engram_overlay:$engram_gate:ro")
fi
if [[ -n "$pr3011_mega_moe_overlay" ]]; then
  mega_moe_model="$package/xllm/python/models/deepseek_v41.py"
  [[ $(sha256sum "$mega_moe_model" | cut -d ' ' -f 1) == 53956c76c5e93b0f74e8bd227469a7a06196a8d0e0ff06e44d1623106125368f ]]
  python_overlays+=(-v "$pr3011_mega_moe_overlay:$mega_moe_model:ro")
fi
if [[ -n "$csa2_query_tile_overlay" ]]; then
  csa2_attention="$package/xllm/python/attention/csa2_attention.py"
  [[ $(sha256sum "$csa2_attention" | cut -d ' ' -f 1) == 185385106bf9d97fd0d441d2c395a160b3415fbd2c51a9850b00d15f67784131 ]]
  [[ $(sha256sum "$csa2_query_tile_overlay" | cut -d ' ' -f 1) == 313f336dd3b0db4a7cb8c4b6328e3793077967659d02362f5d57cac74b5ed542 ]]
  python_overlays+=(-v "$csa2_query_tile_overlay:$csa2_attention:ro")
fi
if [[ -n "$selected_prefill" ]]; then
  csa2_attention="$package/xllm/python/attention/csa2_attention.py"
  [[ $(sha256sum "$csa2_attention" | cut -d ' ' -f 1) == a8d4b0d7ba79aaec258a458926a6b0ba20c40c12b1568334e53cbc663910c90f ]]
  [[ $(sha256sum "$selected_prefill" | cut -d ' ' -f 1) == f4f83ab0e5698b437fd8ba4e0309a98aaf68fa1121c2742598c2144a135fc97f ]]
  python_overlays+=(-v "$selected_prefill:$csa2_attention:ro")
fi

if [[ -n "$trial_stage" ]]; then
  trial_profile=eager
  [[ "$acl_trial" == 0 ]] || trial_profile=acl
  [[ -z "$selected_prefill" ]] || trial_profile=selected-prefill
  run=$(mktemp -d -- "$root/xllm-v41-$trial_profile-trial.XXXXXX")
  pointer="log/active-xllm-v41-$trial_profile-trial.txt"
elif [[ -n "$local_smoke_stage" ]]; then
  run=$(mktemp -d -- "$root/xllm-a3-current-peer-smoke.XXXXXX")
  pointer=log/active-xllm-a3-current-peer-smoke.txt
elif [[ "$runtime_profile" == pr3011 ]]; then
  run=$(mktemp -d -- "$root/xllm-a3-pr3011-run.XXXXXX")
  pointer=log/active-xllm-a3-pr3011-run.txt
  if [[ -n "$pr3011_run_stage" ]]; then
    pointer="$pr3011_run_stage/run.path"
  fi
  sha256sum "$staged/package-files.sha256" >"$run/package-manifest.sha256"
elif [[ "$runtime_profile" == current ]]; then
  run=$(mktemp -d -- "$root/xllm-a3-current-run.XXXXXX")
  pointer=log/active-xllm-a3-current-run.txt
else
  run=$(mktemp -d -- "$root/xllm-cann93-run.XXXXXX")
  pointer=log/active-xllm-cann93-run.txt
fi
printf '%s\n' "$run" >"$pointer.next"
mv -f -- "$pointer.next" "$pointer"
if [[ -n "$pr3011_triton_seed" ]]; then
  ionice -c 3 nice -n 15 python3 -B "$pr3011_triton_seed/stage_triton_warmup_seed.py" apply \
    "$pr3011_triton_seed/triton-seed" "$pr3011_triton_seed/runtime" "$run" \
    --image "$image" --indexer int8 >"$run/triton-seed.json"
fi
if [[ -n "$projection_overlay" ]]; then
  sha256sum "$projection_overlay" >"$run/projection-overlay.sha256"
fi
if [[ -n "$initializer_overlay" ]]; then
  sha256sum "$initializer_overlay" >"$run/optional-tilelang-overlay.sha256"
fi
if [[ -n "$engram_lock_overlay" ]]; then
  sha256sum "$engram_lock_overlay" >"$run/engram-lock-overlay.sha256"
fi
if [[ -n "$csa2_query_tile_overlay" ]]; then
  sha256sum "$csa2_query_tile_overlay" >"$run/csa2-query-tile-overlay.sha256"
fi
if [[ -n "$selected_prefill" ]]; then
  sha256sum "$selected_prefill" >"$run/csa2-selected-prefill-overlay.sha256"
fi
source "$root/acquire_910c_node.sh"
device_wait=${TASK18_XLLM_DEVICE_WAIT_SECONDS:-2700}
TASK18_MAX_IDLE_HBM_MIB=${TASK18_MAX_IDLE_HBM_MIB:-16384} acquire_910c_node "$pool" "$run/npu-before.txt" "$device_wait"
exec {bench_fd}<>"$benchmark_lock"
if ! flock -n "$bench_fd"; then
  [[ "$runtime_profile" != current && "$runtime_profile" != pr3011 ]] || exit 73
  exit 1
fi
for port in {18518..18533} 18600 18601; do
  [[ -z $(ss -Hl "sport = :$port") ]]
done

name="task18-xllm-${run##*/}"
owns_container() {
  [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]
}
cleanup() {
  if owns_container; then
    docker stop --time 40 "$name" >/dev/null 2>&1 || true
    docker logs "$name" >"$run/docker.log" 2>&1 || true
    docker rm "$name" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM

devices=()
for n in {0..15}; do devices+=(--device "/dev/davinci$n"); done
docker run -d --name "$name" --label task=TASK-18 --label "task18.run=$name" \
  --runtime runc --network host --privileged --ipc private --shm-size 384g --memory 1500g \
  --ulimit memlock=-1 --cap-add IPC_LOCK "${devices[@]}" \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$root:$root:ro" -v "$run:$run" -v "$model:/model:ro" "${python_overlays[@]}" -w "$candidate" \
  -e "XLLM_PACKAGE_DIR=$package" -e "XLLM_TASK_ROOT=$root" -e "XLLM_RUN_DIR=$run" -e "XLLM_RUNTIME_PROFILE=$runtime_profile" \
  -e "XLLM_SMOKE_NO_DRAFT=$smoke_no_draft" \
  -e "XLLM_SMOKE_AUTO_INDEXER=$smoke_auto_indexer" \
  -e "XLLM_SMOKE_LAZY_GRAPH=$smoke_lazy_graph" \
  -e "XLLM_V41_DSPARK_EAGER_TRIAL=$eager_trial" \
  -e "XLLM_V41_DSPARK_ACL_TRIAL=$acl_trial" \
  -e "XLLM_ENGRAM_HASH_STATE=$engram_hash_state" \
  -e "XLLM_MAX_CACHE_SIZE=$kv_cache_budget" -e XLLM_ENGRAM_EAGER_GATE_ROWS=512 \
  -e XLLM_API_ADMISSION_LIMIT=32 "${legacy_env[@]}" \
  -e PYTHONDONTWRITEBYTECODE=1 --entrypoint /bin/bash "$image" -lc '
    set -e
    source /usr/local/Ascend/cann/set_env.sh
    test "$CANN_VERSION" = 9.3.0
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ "$XLLM_RUNTIME_PROFILE" != pr2844 ]]; then
      export TRITON_BINARY_PATH="$XLLM_PACKAGE_DIR/xllm/triton_npu/binary"
      exec bash /opt/xllm/docker/entrypoint.sh bash "$XLLM_TASK_ROOT/launch_xllm_pr2844_ranks.sh"
    fi
    exec bash "$XLLM_TASK_ROOT/launch_xllm_pr2844_ranks.sh"
  ' >"$run/container.id"

deadline=$((SECONDS + 2700))
until curl -fsS --noproxy '*' --max-time 5 http://127.0.0.1:18518/v1/models >"$run/models.json.next" 2>/dev/null; do
  [[ $(docker inspect --format '{{.State.Running}}' "$name") == true && $SECONDS -lt $deadline ]] || exit 76
  sleep 15
done
mv -- "$run/models.json.next" "$run/models.json"
if [[ -n "$pr3011_engram_overlay" ]]; then
  expected=$(sha256sum "$pr3011_engram_overlay" | cut -d ' ' -f 1)
  measured=$(docker exec "$name" sha256sum "$engram_gate" | cut -d ' ' -f 1)
  [[ "$expected" == "$measured" ]]
  printf '%s\n' "$measured" >"$run/engram-eager-gate-overlay.sha256"
fi
if [[ -n "$pr3011_mega_moe_overlay" ]]; then
  expected=$(sha256sum "$pr3011_mega_moe_overlay" | cut -d ' ' -f 1)
  measured=$(docker exec "$name" sha256sum "$mega_moe_model" | cut -d ' ' -f 1)
  [[ "$expected" == "$measured" ]]
  printf '%s\n' "$measured" >"$run/mega-moe-eager-overlay.sha256"
fi
if [[ -n "$pr3011_mc2_launcher" ]]; then
  expected=$(sha256sum "$pr3011_mc2_launcher" | cut -d ' ' -f 1)
  measured=$(docker exec "$name" sha256sum "$root/launch_xllm_pr2844_ranks.sh" | cut -d ' ' -f 1)
  [[ "$expected" == "$measured" ]]
  printf '%s\n' "$measured" >"$run/mc2-rank-launcher.sha256"
fi
if [[ -n "$pr3011_mc2_prefill_model" ]]; then
  expected=$(sha256sum "$pr3011_mc2_prefill_model" | cut -d ' ' -f 1)
  measured=$(docker exec "$name" sha256sum "$mc2_model" | cut -d ' ' -f 1)
  [[ "$expected" == "$measured" ]]
  printf '%s\n' "$measured" >"$run/mc2-prefill-model.sha256"
fi
trial_request_id=
request_headers=()
if [[ -n "$trial_stage" ]]; then
  trial_request_id="task18-$trial_profile-${run##*.}"
  request_headers=(-H "x-request-id: $trial_request_id")
elif [[ "$runtime_profile" == pr3011 ]]; then
  trial_request_id="task18-pr3011-${run##*.}"
  request_headers=(-H "x-request-id: $trial_request_id")
fi
request_timeout=180
request_body='{"model":"Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8","prompt":"Continue with a sentence about arithmetic: two plus two equals","max_tokens":16,"min_tokens":16,"temperature":0,"ignore_eos":true}'
expected_prompt_tokens=
if [[ -n "$selected_prefill" ]]; then
  python3 - "$selected_inputs" "$run/selected-prefill-request.json" "$request_body" <<'PY'
import json
from pathlib import Path
import sys

inputs, request = map(Path, sys.argv[1:3])
with inputs.open() as rows:
    prompt = json.loads(next(rows))['question']
payload = json.loads(sys.argv[3])
payload['prompt'] = prompt
request.write_text(json.dumps(payload))
PY
  request_body="@$run/selected-prefill-request.json"
  request_timeout=1200
  expected_prompt_tokens=262144
fi
curl --noproxy '*' --fail-with-body -sS --max-time "$request_timeout" http://127.0.0.1:18518/v1/completions \
  -H 'Content-Type: application/json' "${request_headers[@]}" --data-binary "$request_body" \
  >"$run/generation.json"
python3 - "$run/generation.json" "$trial_request_id" "$acl_trial" "$expected_prompt_tokens" "$runtime_profile" <<'PY'
import json
from pathlib import Path
import re
import sys

generation = Path(sys.argv[1])
response = json.loads(generation.read_bytes())
assert response['usage']['completion_tokens'] == 16
assert response['choices'][0]['text'].strip()
if sys.argv[4]:
    assert response['usage']['prompt_tokens'] == int(sys.argv[4])
request_id = sys.argv[2]
if request_id:
    rank_zero = generation.parent / 'rank-0.log'
    candidates = [line for line in rank_zero.read_text().splitlines() if f'x-request-id: {request_id},' in line]
    stats = [
        match.groups()
        for line in candidates
        if (match := re.search(r'speculative_accepted_tokens: (\d+), speculative_proposed_tokens: (\d+), speculative_verified_rounds: (\d+)', line))
    ]
    [(accepted, proposed, rounds)] = stats
    accepted, proposed, rounds = map(int, (accepted, proposed, rounds))
    assert rounds > 0 and proposed == 4 * rounds and 0 <= accepted <= proposed
    rank_logs = [rank.read_text() for rank in generation.parent.glob('rank-*.log')]
    graph_replays = sum('Python serving ACL graph replay: model=DeepseekV41ForCausalLM ' in log
                        for log in rank_logs)
    draft_graph_replays = sum(
        'Python serving ACL graph replay: model=DeepseekV41DSparkForCausalLM ' in log
        for log in rank_logs
    )
    selected_prefill_ranks = sum('DeepSeek-V4.1 selected-key prefill active:' in log for log in rank_logs)
    receipt = {
        'request_id': request_id, 'verified_rounds': rounds,
        'proposed_tokens': proposed, 'accepted_tokens': accepted,
        'target_graph_replay_ranks': graph_replays,
        'selected_prefill_ranks': selected_prefill_ranks,
    }
    if sys.argv[3] == '1':
        assert graph_replays == 16
    if sys.argv[5] == 'pr3011':
        assert graph_replays == 16 and draft_graph_replays == 16
        receipt['draft_graph_replay_ranks'] = draft_graph_replays
    if sys.argv[4]:
        assert selected_prefill_ranks
    (generation.parent / 'draft-verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
PY
date -Iseconds >"$run/smoke-passed"
[[ -z "$local_smoke_stage" || "$local_acl_bench" == 1 ]] || exit 0
campaign_args=(--campaign-seconds 10800)
benchmark_client="$root/run_xllm_aisbench.py"
if [[ -n "$pr3011_mc2_launcher" ]]; then
  benchmark_client="$pr3011_mc2_client"
fi
if [[ -n "$pr3011_mega_moe_overlay" ]]; then
  benchmark_client="$pr3011_mega_moe_client"
fi
if [[ "$kv_cache_budget" != 6442450944 ]]; then
  benchmark_client="$pr3011_run_stage/run_xllm_aisbench.py"
fi
if [[ "$runtime_profile" == pr3011 ]]; then
  campaign_args=(--campaign-seconds 43200 --phase-seconds 5400)
fi
if [[ -n "$pr3011_warmup_client" ]]; then
  benchmark_client="$pr3011_warmup_client"
  campaign_args=(--campaign-seconds 5500 --phase-seconds 5400 --warmup-only)
fi
benchmark_status=0
python3 "$benchmark_client" --task-root "$root" --engine xllm --run "$run" --model "$model" \
  --reference-tools "$root/aisbench-tools" "${campaign_args[@]}" --profiles "${profiles[@]}" || benchmark_status=$?
if [[ "$runtime_profile" == pr3011 ]]; then
  # Score the frozen performance windows before submitting retrieval probes.
  for profile in "${profiles[@]}"; do
    formal="$run/aisbench/formal_${profile}_validated.json"
    [[ -s "$formal" ]] || continue
    if ! python3 -B - "$formal" "$profile" <<'PY'
from pathlib import Path
import json
import sys

score = json.loads(Path(sys.argv[1]).read_bytes())
req = score['request']
sys.exit(0 if score['steady_activity_passed']
         and score['xllm_counters']['zero_prefix_hits_with_expected_admissions']
         and req['exact_actual_inputs_match_shared_dataset']
         and (req['input_tokens'], req['successful'], req['output_tokens'], req['max_concurrency'])
             == (int(sys.argv[2]), 32, 1024, 16) else 1)
PY
    then
      continue
    fi
    receipt="$run/fixed-answer-$profile.json"
    docker exec -i -e no_proxy=127.0.0.1,localhost "$name" python3 -B - pr3011 --input-tokens "$profile" \
      --url http://127.0.0.1:18518/v1/completions <"$quality_probe" >"$receipt.next"
    mv -- "$receipt.next" "$receipt"
  done
fi
exit "$benchmark_status"
