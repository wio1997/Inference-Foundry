"""Compare real W8A8 GEMMs while observing shared-expert reuse and EP ordering."""

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch_npu


def load(path, distributed):
    tree = ast.parse(Path(path).read_bytes())
    src = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4MoE")
    names = {"_reduce_moe_outputs", "_reduce_ep_then_add_shared_rows", "_shared_expert_output"}
    body = [node for node in src.body if isinstance(node, ast.FunctionDef) and node.name in names]
    cls = ast.ClassDef(name="Model", bases=[], keywords=[], body=body, decorator_list=[], type_params=[])
    scope = {"torch": torch, "distributed": distributed}
    code = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    exec(compile(code, path, "exec"), scope)
    return scope["Model"]()


class Collective:
    def __init__(self):
        self.events = []

    def moe_ep_all_reduce(self, out):
        self.events.append("ep_reduce")
        out.add_(0.125)


class Expert:
    def __init__(self, log):
        self.log = log
        device = "npu:0"
        self.weights = (
            torch.randint(-32, 32, (5120, 4608), dtype=torch.int8, device=device),
            torch.randint(-32, 32, (2304, 5120), dtype=torch.int8, device=device),
        )
        self.scales = (torch.full((4608,), 0.003, device=device), torch.full((5120,), 0.003, device=device))

    def __call__(self, x):
        self.log.append(int(x.size(0)))
        y = self.project(x, 0)
        y = torch_npu.npu_clipped_swiglu(y, dim=-1, alpha=1.0, limit=10.0, bias=0.0, interleaved=False)
        return self.project(y, 1)

    def project(self, x, i):
        v, scales = torch_npu.npu_dynamic_quant(x)
        return torch_npu.npu_quant_matmul(v, self.weights[i], self.scales[i], pertoken_scale=scales.view(-1),
                                         output_dtype=torch.bfloat16)


def observe(fn):
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    y = fn()
    end.record()
    torch.npu.synchronize()
    return y, {"extra_peak_bytes": torch.npu.max_memory_allocated() - before,
               "device_ms": start.elapsed_time(end)}


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.manual_seed(88541)
    events = Collective()
    a, b = [load(path, events) for path in sys.argv[1:]]
    expert = Expert(events.events)
    summaries = []
    for rows, gated in ((4097, False), (8705, True)):
        hidden = torch.randn((rows, 5120), dtype=torch.bfloat16, device="npu:0")
        routed = torch.randn_like(hidden)
        for m in (a, b):
            m.cfg = SimpleNamespace(ep_size=16, tp_size=16)
            m.moe_tp_size = 1
            m.shared_experts = expert
            m.shared_expert_gate_is_loaded = gated
            m.shared_expert_gate = lambda x: x[:, :1]
        for _ in range(2):
            a._reduce_moe_outputs(routed.clone(), b._shared_expert_output(hidden))
            b._reduce_ep_then_add_shared_rows(routed.clone(), hidden, 4096)
        events.events.clear()
        reference_storage = routed.clone()
        ref, metrics_ref = observe(lambda: a._reduce_moe_outputs(reference_storage, b._shared_expert_output(hidden)))
        assert events.events == [rows, "ep_reduce"]
        events.events.clear()
        output_storage = routed.clone()
        trial, metrics_trial = observe(lambda: b._reduce_ep_then_add_shared_rows(output_storage, hidden, 4096))
        expected_rows = [min(4096, rows - offset) for offset in range(0, rows, 4096)]
        assert events.events == ["ep_reduce", *expected_rows]
        assert trial.data_ptr() == output_storage.data_ptr()
        torch.testing.assert_close(ref, trial, rtol=0.01, atol=0.001)
        summaries.append({"rows": rows, "gated": gated, "tp": 1, "ep_collectives_called": 1,
                          "tiled_rows": expected_rows, "max_abs_bf16_error": (ref.float()-trial.float()).abs().max().item(),
                          "exact_output": torch.equal(ref,trial), "baseline": metrics_ref, "candidate": metrics_trial})
    print(json.dumps({"scoped_npu":True,"ep_reduction_replaced_with_local_replay":True,"cases":summaries}))


if __name__ == "__main__":
    main()
