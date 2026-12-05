"""Compare host-staged A3 W8A8 MoE layout with the pinned native conversion."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu


def load_candidate(path):
    parsed = ast.parse(path.read_bytes())
    method = next(node for node in parsed.body if isinstance(node, ast.FunctionDef)
                  and node.name == '_prepare_host_staged_w8a8_weights')
    context = {'torch': torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), context)
    return context[method.name]


def make_moe(weights, scales):
    linear = []
    for weight_cpu, scale_cpu in zip(weights, scales):
        weight = torch.nn.Parameter(weight_cpu.to('npu'), requires_grad=False)
        weight.weight_scale = scale_cpu.to('npu')
        linear.append(SimpleNamespace(weight=weight))
    return SimpleNamespace(linear1=linear[0], linear2=linear[1])


def baseline(moe):
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod
    from vllm_ascend.quantization.quant_type import QuantType

    gate = moe.linear1.weight
    down = moe.linear2.weight
    return AscendW8A8DynamicFusedMoEMethod.prepare_stacked_weights(
        gate.data, down.data, gate.weight_scale, down.weight_scale,
        QuantType.W8A8, params_dtype=torch.bfloat16,
    )


def run_case(method, weights, scales, consumes_weights):
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    torch.npu.empty_cache()
    moe = make_moe(weights, scales)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    result = method(moe)
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated()
    if consumes_weights:
        assert moe.linear1.weight is None and moe.linear2.weight is None
    formats = [int(torch_npu.get_npu_format(weight)) for weight in result[:2]]
    assert formats == [ACL_FORMAT_FRACTAL_NZ, ACL_FORMAT_FRACTAL_NZ], formats
    # Read back the logical ND representation after capturing the allocation peak.
    copies = [torch_npu.npu_format_cast(weight, 2).cpu() for weight in result[:2]]
    copies.extend(scale.cpu() for scale in result[2:])
    return copies, {'allocated_before_bytes': before, 'peak_allocated_bytes': peak}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    assert torch.npu.device_count() >= 1
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    candidate = load_candidate(args.candidate)

    outcomes = []
    for experts, hidden, expansion in ((2, 128, 256), (12, 2048, 4096)):
        weights = [torch.randint(-127, 128, size, dtype=torch.int8) for size in
                   ((experts, expansion, hidden), (experts, hidden, expansion // 2))]
        scales = [torch.rand(experts, weight.shape[1], 1) for weight in weights]
        expected, original = run_case(baseline, weights, scales, consumes_weights=False)
        observed, staged = run_case(candidate, weights, scales, consumes_weights=True)
        for left, right in zip(expected, observed):
            assert left.dtype == right.dtype
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        outcomes.append({'weight_shapes': [list(weight.shape) for weight in weights],
                         'original': original, 'host_staged': staged,
                         'peak_bytes_saved': original['peak_allocated_bytes'] - staged['peak_allocated_bytes']})
    assert outcomes[-1]['peak_bytes_saved'] > 0, outcomes
    print(json.dumps({'scopes': 'Pinned W8A8 native NZ and scale equality on one 910C',
                      'cases': outcomes}, indent=2), flush=True)


if __name__ == '__main__':
    main()
