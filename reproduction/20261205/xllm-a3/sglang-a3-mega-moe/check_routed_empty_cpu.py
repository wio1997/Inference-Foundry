"""Exercise the actual routed adapter's empty sender path with CPU tensors."""

import json
import sys
from types import ModuleType, SimpleNamespace

import torch


runtime = ModuleType("sglang.srt.runtime_context")
runtime.get_parallel = lambda: None
dp_attention = ModuleType("sglang.srt.layers.dp_attention")
sys.modules[runtime.__name__] = runtime
sys.modules[dp_attention.__name__] = dp_attention
sys.modules["torch_npu"] = ModuleType("torch_npu")

from sglang_mega_moe_routed import HIDDEN, MAX_ROWS, RoutedExperts, TOP_K  # noqa: E402


def main():
    calls = []

    def transport(hidden, ids, weights, *args, x_active_mask, **kwargs):
        calls.append((hidden.shape[0], ids.tolist(), weights.tolist(), x_active_mask.tolist()))
        return torch.full_like(hidden, 7), None

    adapter = RoutedExperts(transport, None, ([], [], [], []))
    for shape in (0, 2):
        hidden = torch.zeros((shape, HIDDEN), dtype=torch.bfloat16)
        weights = torch.ones((shape, TOP_K))
        if shape:
            weights[1].zero_()
        route = SimpleNamespace(topk_ids=torch.ones(shape, TOP_K, dtype=torch.int32), topk_weights=weights)
        output = adapter(hidden, route, dispatch_rows=4)
        assert output.shape == hidden.shape
        if shape:
            assert torch.all(output[0] == 7) and torch.all(output[1] == 0)
    assert calls[0] == (4, [[0] * TOP_K] * 4, [[0] * TOP_K] * 4, [0] * 4)
    assert calls[1][0] == 4 and calls[1][3] == [1, 0, 0, 0]
    for tokens, expected in ((None, 0), ([0, 0, 0, 0], 1), ([0, 1, MAX_ROWS, 9], MAX_ROWS),
                             ([0, 1, MAX_ROWS + 1, 9], 0)):
        dp_attention.get_dp_global_num_tokens = lambda: tokens
        assert adapter.batch_dispatch_rows() == expected
    print(json.dumps({"empty_sender_still_calls_transport": True, "shared_physical_dispatch_rows": 4,
                      "empty_output_shape_preserved": True, "mixed_padding_checked": True,
                      "dp_global_max_rows_checked": True, "hardware_transport_measured": False}))


if __name__ == "__main__":
    main()
