// Compile against the pinned xLLM AscendC API and the serving TorchNPU.
#include <torch/library.h>
#include <torch/types.h>

#include <string>
#include <string_view>
#include <tuple>

#include "csrc/npu/ascendc_api.h"
#include "op_plugin/utils/op_api_common_base.h"

namespace xllm_kernel {
namespace {

constexpr char kLaunch[] = "aclnnXllmKernelDispatchFFNCombine";
constexpr char kWorkspace[] = "aclnnXllmKernelDispatchFFNCombineGetWorkspaceSize";

const AscendcApi& api() {
  static const auto loaded = load_ascendc_api(kLaunch, kWorkspace);
  return loaded;
}

void GetApiFunc(const char* name, const char*, void*& launch, void*& workspace) {
  TORCH_CHECK(std::string_view(name) == kLaunch, "Unexpected fused EP symbol");
  launch = api().launch;
  workspace = api().workspace;
}

void prepare_fused_ep() {
  api();
}

std::tuple<torch::Tensor, torch::Tensor> run_fused_ep(
    const torch::Tensor& hidden,
    const torch::Tensor& weight1,
    const torch::Tensor& weight2,
    torch::Tensor expert_ids,
    const torch::Tensor& scale1,
    const torch::Tensor& scale2,
    const torch::Tensor& probabilities,
    const torch::Tensor& active,
    std::string group,
    int64_t capacity,
    double clamp) {
  const torch::DeviceGuard guard(hidden.device());
  TORCH_CHECK(hidden.dim() == 2 && hidden.scalar_type() == at::kBFloat16);
  TORCH_CHECK(weight1.dim() == 3 && weight2.dim() == 3);
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt && expert_ids.dim() == 2);
  TORCH_CHECK(expert_ids.sizes() == probabilities.sizes());
  TORCH_CHECK(probabilities.scalar_type() == at::kFloat);
  TORCH_CHECK(active.scalar_type() == at::kBool && active.dim() == 1);
  TORCH_CHECK(active.size(0) == hidden.size(0) && expert_ids.size(0) == hidden.size(0));
  TORCH_CHECK(scale1.scalar_type() == at::kLong && scale2.scalar_type() == at::kLong);
  TORCH_CHECK(capacity > 0 && !group.empty());
  auto output = torch::empty_like(hidden);
  auto counts = torch::empty({weight1.size(0)}, expert_ids.options());
  const torch::TensorList weights1(&weight1, 1), weights2(&weight2, 1);
  const torch::TensorList scales1(&scale1, 1), scales2(&scale2, 1);
  char* group_name = group.data();
  EXEC_NPU_CMD_EXT(aclnnXllmKernelDispatchFFNCombine,
                   hidden, weights1, weights2, expert_ids, scales1, scales2,
                   probabilities, active, group_name, capacity, clamp,
                   output, counts);
  return {output, counts};
}

TORCH_LIBRARY(task18_xllm_fused_ep, m) {
  m.def("prepare() -> ()", &prepare_fused_ep);
  m.def("dispatch(Tensor hidden, Tensor weight1, Tensor weight2, Tensor(a!) expert_ids, "
        "Tensor scale1, Tensor scale2, Tensor probabilities, Tensor active, str group, "
        "int capacity, float clamp) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(task18_xllm_fused_ep, PrivateUse1, m) {
  m.impl("dispatch", TORCH_FN(run_fused_ep));
}
}  // namespace
}  // namespace xllm_kernel
