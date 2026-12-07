"""Compare full and four-way projection slices for V4.1 Decode on A3."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch_npu


def measure(full, shard):
    samples = {"full": [], "one_of_four": []}
    methods = dict(full=full, one_of_four=shard)
    for first, second in [("full", "one_of_four"), ("one_of_four", "full")] * 2:
        for name in (first, second):
            torch.npu.synchronize()
            start = perf_counter()
            for _ in range(12):
                methods[name]()
            torch.npu.synchronize()
            samples[name].append(round((perf_counter() - start) * 1000 / 12, 4))
    return {"samples_ms": samples, "medians_ms": {name: median(v) for name, v in samples.items()}}


@torch.inference_mode()
def probe():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    generator = torch.Generator().manual_seed(6819)
    dtype = torch.bfloat16
    device = "npu:0"

    def floating(shape, scale=1.0):
        return (torch.randn(shape, generator=generator) * scale).to(device=device, dtype=dtype)

    q_weight_cpu = torch.randint(-120, 121, (32768, 1280), generator=generator, dtype=torch.int8)
    q_scale = torch.linspace(0.0001, 0.0003, 32768, dtype=torch.float32, device=device)

    def prepare(weight):
        return torch_npu.npu_format_cast(weight.T.contiguous().to(device), 29)

    q_weight = prepare(q_weight_cpu)
    q_shards = [prepare(part) for part in q_weight_cpu.chunk(4, dim=0)]
    del q_weight_cpu
    value_weight = floating((8, 4096, 1024), 4096 ** -0.5)
    value_shards = value_weight.chunk(4, dim=0)

    def project_query(activations, w, scale):
        codes, row_scale = torch_npu.npu_dynamic_quant(activations, dst_type=torch.int8)
        return torch_npu.npu_quant_matmul(
            codes, w, scale, pertoken_scale=row_scale.reshape(-1), bias=None, output_dtype=dtype
        )

    def project_value(activations, w):
        return torch_npu.npu_transpose_batchmatmul(
            activations, w, bias=None, scale=None, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2), batch_split_factor=1,
        )

    cases = []
    for rows in (5, 20):
        q_input = floating((rows, 1280))
        v_input = floating((rows, 8, 4096))
        v_input_shards = [p.contiguous() for p in v_input.chunk(4, dim=1)]

        def q_full():
            return project_query(q_input, q_weight, q_scale)

        def q_part():
            return project_query(q_input, q_shards[0], q_scale[:8192])

        def v_full():
            return project_value(v_input, value_weight)

        def v_part():
            return project_value(v_input_shards[0], value_shards[0])

        q_combined = torch.cat([project_query(q_input, w, scale) for w, scale in zip(q_shards, q_scale.chunk(4))], dim=1).cpu()
        v_combined = torch.cat([project_value(x, w) for x, w in zip(v_input_shards, value_shards)], dim=1).cpu()
        for name, full, part, combined in [("wq_b", q_full, q_part, q_combined), ("wo_a", v_full, v_part, v_combined)]:
            expected = full().cpu()
            torch.testing.assert_close(combined, expected, rtol=0.008, atol=0.008)
            timing = measure(full, part)
            cases.append({"rows": rows, "projection": name, "bitwise_equal": torch.equal(combined, expected),
                          "maximum_difference": (combined.float() - expected.float()).abs().max().item(), **timing})
    return {"scope": "Single die, synthetic input with real projection shapes and native operator dtypes. No collective, attention or whole-model timing.",
            "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(probe(), indent=2) + "\n")
