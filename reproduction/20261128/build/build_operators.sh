#!/usr/bin/env bash
# Run inside the pinned donor image without NPU devices.
set -euo pipefail
source /usr/local/Ascend/cann-9.2.0/set_env.sh
vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-}"
source "$vendor/bin/set_env.bash"
export ASCEND_CUSTOM_OPP_PATH="$vendor:${ASCEND_CUSTOM_OPP_PATH:-}"
test -r "$vendor/op_impl/ai_core/tbe/op_tiling/liboptiling.so"
! compgen -G '/dev/davinci*'
recipe=/vllm-workspace/vllm-ascend/csrc/build/binary/ascend910_93
prepare() {
  local op="$1" wrapper="$2" patch_file="$3" strip="$4" header="$5" expected="$6"
  mkdir -p "/build/$op/out"
  cp "$recipe/src/$op/$wrapper.py" "/build/$op/"
  cp -r "$recipe/src/$op/op_kernel" "/build/$op/"
  printf '%s  %s\n' "$expected" "/build/$op/op_kernel/$header" | sha256sum -c
  patch -d "/build/$op/op_kernel/$(dirname "$header")" "-p$strip" < "/publication/patches/$patch_file"
}
qli=vllm_ascend_quant_lightning_indexer_v2
qli_wrapper=VllmAscendQuantLightningIndexerV2
prepare "$qli" "$qli_wrapper" a3_mode2_mask.patch 0 arch22/quant_lightning_indexer_v2_service_vector_arch22.h \
  fcddf4e682e5c742f1190dbe673da909bcdf745dbd6dc1cb66f700fa9b41b8a8
bash "$recipe/gen/$qli_wrapper-$qli-0.sh" --kernel-src="/build/$qli/op_kernel" \
  "/build/$qli/$qli_wrapper.py" "/build/$qli/out"

fuseep=dispatch_ffn_combine
prepare "$fuseep" DispatchFFNCombine fused_ep_peer_combine_v1.patch 1 dispatch_ffn_combine_kernel.hpp \
  7dcef4c08c4c47e38bdd01aef0dee997798658ee4d7b871c8e6c70f7ffe596ba
for variant in 0 1 2; do
  bash "$recipe/gen/DispatchFFNCombine-$fuseep-$variant.sh" --kernel-src="/build/$fuseep/op_kernel" \
    "/build/$fuseep/DispatchFFNCombine.py" "/build/$fuseep/out"
done
