"""Compare candidate-mask expansion on one leased Ascend 910C logical device."""

import json
from statistics import median
from time import perf_counter

import torch
import torch_npu  # noqa: F401


BLOCK = 8
SAMPLES = 5
REPEATS = 10


def measure(step):
    wall_ms = []
    device_ms = []
    for _ in range(SAMPLES):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        torch.npu.synchronize()
        wall = perf_counter()
        start.record()
        for _ in range(REPEATS):
            step()
        end.record()
        end.synchronize()
        wall_ms.append((perf_counter() - wall) * 1000 / REPEATS)
        device_ms.append(start.elapsed_time(end) / REPEATS)
    return {
        "wall_ms_median": median(wall_ms), "device_ms_median": median(device_ms),
        "wall_ms_samples": wall_ms, "device_ms_samples": device_ms,
    }


def probe(rows, blocks, width):
    device = torch.device("npu:0")
    shape = (rows, blocks)
    first = torch.arange(rows * blocks, device=device).reshape(shape).remainder(11) < 4
    later = first.logical_not()
    later[0].fill_(False)
    mask = first.clone()
    columns = torch.arange(width, device=device, dtype=torch.int64) // BLOCK
    original = lambda: mask.repeat_interleave(BLOCK, dim=-1)[..., :width]
    variants = {
        "repeat_interleave": original,
        "broadcast_copy": lambda: mask.unsqueeze(-1).expand(-1, -1, BLOCK).reshape(rows, -1)[..., :width],
        "precomputed_index_select": lambda: mask.index_select(-1, columns),
    }
    mask.copy_(later)
    expected_later = original()
    mask.copy_(first)
    expected_first = original()
    result = {}
    for name, implementation in variants.items():
        mask.copy_(first)
        torch.testing.assert_close(implementation(), expected_first, atol=0, rtol=0)
        mask.copy_(later)
        torch.testing.assert_close(implementation(), expected_later, atol=0, rtol=0)
        eager = measure(implementation)

        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            implementation()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = implementation()
        for values, expected in ((first, expected_first), (later, expected_later), (first, expected_first)):
            mask.copy_(values)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(output, expected, atol=0, rtol=0)
        result[name] = {"eager": eager, "aclgraph": measure(graph.replay), "exact": True}
    return {"input_shape": shape, "width": width, "block_size": BLOCK, "variants": result}


if __name__ == "__main__":
    if torch.npu.device_count() != 1:
        raise RuntimeError("The probe requires one logical device")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    with torch.inference_mode():
        cases = [probe(5, 4098, 32784), probe(5, 4098, 32777), probe(20, 4098, 32777)]
    print(json.dumps({"scope": "Boolean candidate-mask materialization on one 910C device",
                      "repeats_per_sample": REPEATS, "cases": cases}, indent=2))
