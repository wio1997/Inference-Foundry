#include "dispatch_gmm_combine_decode.cpp"

#include <pybind11/stl.h>

namespace {

std::tuple<torch::Tensor, torch::Tensor> dispatch(
    const torch::Tensor& inputs,
    const torch::Tensor& expert_ids,
    const std::vector<torch::Tensor>& gate_up_weights,
    const std::vector<torch::Tensor>& gate_up_scales,
    const std::vector<torch::Tensor>& down_weights,
    const std::vector<torch::Tensor>& down_scales,
    const torch::Tensor& route_weights,
    const torch::Tensor& active,
    const std::string& group,
    int64_t ep_rank
) {
    constexpr int64_t ep_ranks = 16;
    constexpr int64_t experts = 384;
    // The tiler requires this attribute to be one. The zero shared-rank
    // argument keeps all 16 ranks assigned to routed experts.
    constexpr int64_t shared_expert_attribute = 1;
    constexpr int64_t shared_expert_ranks = 0;
    return xllm::kernel::npu::apply_npu_dispatch_gmm_combine_decode(
        inputs, expert_ids, gate_up_weights, gate_up_scales, down_weights, down_scales,
        route_weights, std::nullopt, active, group, ep_ranks, ep_rank, experts,
        shared_expert_attribute, shared_expert_ranks, 0, inputs.size(0) * ep_ranks
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("available", &xllm::kernel::npu::has_dispatch_gmm_combine_decode);
    module.def("dispatch", &dispatch);
}
