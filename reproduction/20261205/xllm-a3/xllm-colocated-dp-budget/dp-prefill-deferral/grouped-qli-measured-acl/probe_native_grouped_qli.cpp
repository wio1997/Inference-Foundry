// Exercise admission and the real CPU cache allocator from the measured ACL build.
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <glog/logging.h>

#include "core/common/options.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_type.h"
#include "core/kv_cache/layout/kv_cache_capacity.h"
#include "core/kv_cache/layout/kv_cache_estimation.h"
#include "core/kv_cache/layout/kv_cache_shape.h"
#include "core/kv_cache/storage/deepseek_v4_kv_cache_impl.h"
#include "core/kv_cache/storage/kv_cache_create_options.h"

namespace {

constexpr int64_t block = 128;
constexpr int64_t head = 512;
constexpr int64_t index_head = 128;

void validate_options(const std::string& mode, const std::string& dtype) {
  const bool acl = mode == "acl";
  xllm::ExecutionConfig::get_instance().enable_graph(acl).disable_graph_warmup(acl);
  xllm::ModelConfig::get_instance().model_impl("python");
  xllm::KVCacheConfig::get_instance().indexer_cache_dtype(dtype);
  xllm::Options options;
  options.dp_size(4).cp_size(1).num_speculative_tokens(4)
      .draft_model_path(std::string("cpu-fixture"))
      .speculative_algorithm("dspark");
  options.validate("deepseek_v41");
  std::cout << "admitted " << mode << ' ' << dtype << '\n';
}

void validate_storage() {
  xllm::ModelArgs target;
  target.model_type("deepseek_v41").n_layers(3).head_dim(head).index_head_dim(index_head)
      .sliding_window(block).compress_ratios({1, 2, 1}).kv_source_layer_ids({0, 1});
  xllm::ModelArgs draft;
  draft.model_type(std::string(xllm::kDeepseekV41DSparkModelType)).n_layers(3)
      .head_dim(head).index_head_dim(index_head).sliding_window(block)
      .compress_ratios({0, 0, 0}).kv_source_layer_ids({});
  xllm::KVCacheEstimateOptions plan;
  plan.block_size = block;
  plan.max_seqs_per_batch = 2;
  plan.max_tokens_per_batch = 512;
  const int64_t swa_blocks = 10;
  const int64_t fixed_bytes = swa_blocks * block * head * (6 * 2 + 2 * 4);
  const int64_t auto_unit_bytes = 3 * block * (head + index_head) * 2;
  const int64_t int8_unit_bytes = 3 * block * (head * 2 + index_head + 2);
  plan.cache_size_in_bytes = fixed_bytes + 128 * auto_unit_bytes;
  auto draft_plan = plan;
  plan.draft_model_args = &draft;
  plan.draft_options = &draft_plan;
  for (bool quantized : {false, true}) {
    plan.indexer_cache_dtype = quantized ? "int8" : "auto";
    draft_plan.indexer_cache_dtype = plan.indexer_cache_dtype;
    const auto cap = xllm::estimate_kv_cache_capacity(target, plan);
    const int64_t units = (plan.cache_size_in_bytes - fixed_bytes) /
                          (quantized ? int8_unit_bytes : auto_unit_bytes);
    TORCH_CHECK(cap.swa_count() == swa_blocks && cap.c1_count() == 2 * units && cap.c2_count() == units,
                "Unexpected capacity with ", plan.indexer_cache_dtype);
    const xllm::KVCacheShape shape(cap, target, 4);
    TORCH_CHECK(shape.has_grouped_cache_layout() && !shape.has_index_cache_scale_shape());
    xllm::KVCacheCreateOptions storage;
    storage.model_type(target.model_type()).block_size(block).head_dim(head).index_head_dim(index_head)
        .compress_ratios(target.compress_ratios()).kv_source_layer_ids(target.kv_source_layer_ids())
        .enable_indexer_cache_quant(quantized);
    for (int layer : {0, 1}) {
      auto tensors = xllm::create_dsv4_cache_tensors(shape, storage, layer);
      const int64_t blocks = layer == 0 ? cap.c1_count() : cap.c2_count();
      TORCH_CHECK(tensors.key_cache.scalar_type() == torch::kBFloat16);
      TORCH_CHECK(tensors.index_cache.scalar_type() == (quantized ? torch::kInt8 : torch::kBFloat16));
      TORCH_CHECK(tensors.index_cache.sizes() == torch::IntArrayRef({blocks, block, 1, index_head}));
      TORCH_CHECK(tensors.indexer_cache_scale.defined() == quantized);
      if (quantized) {
        TORCH_CHECK(tensors.indexer_cache_scale.scalar_type() == torch::kFloat16);
        TORCH_CHECK(tensors.indexer_cache_scale.sizes() == torch::IntArrayRef({blocks, block, 1}));
      }
    }
    TORCH_CHECK(!xllm::create_dsv4_cache_tensors(shape, storage, 2).index_cache.defined());
    storage.model_type(draft.model_type()).compress_ratios(draft.compress_ratios())
        .kv_source_layer_ids(draft.kv_source_layer_ids()).enable_indexer_cache_quant(false);
    const auto tensors = xllm::create_dsv4_cache_tensors(shape, storage, 0);
    TORCH_CHECK(tensors.swa_cache.defined() && !tensors.index_cache.defined() &&
                !tensors.indexer_cache_scale.defined(), "The draft must retain SWA-only storage");
    std::cout << "capacity " << plan.indexer_cache_dtype << ' ' << cap.c1_count() << ' ' << cap.c2_count()
              << ' ' << cap.swa_count() << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = true;
  // A deliberate negative admission test must not run NPU signal cleanup.
  google::InstallFailureFunction([] { std::_Exit(97); });
  TORCH_CHECK(argc == 3, "Expected mode and dtype");
  validate_options(argv[1], argv[2]);
  validate_storage();
  std::cout.flush();
  std::_Exit(0);
}
