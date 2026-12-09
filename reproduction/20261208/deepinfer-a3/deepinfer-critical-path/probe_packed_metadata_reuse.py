"""Check eager Packed Prefill plan reuse with real Ascend operator calls."""

import json
import os
from pathlib import Path

import torch
import torch_npu

from probe_deepinfer_packed_dense_prefill import event_time
from probe_deepinfer_prefill_native_smla import case, load_module


def equal(original, candidate):
    if not all(torch.equal(a, b) for a, b in zip(original, candidate)):
        raise ValueError('Packed Prefill output or LSE changed')


@torch.inference_mode()
def main():
    import vllm_ascend.vllm_ascend_C

    torch.set_num_threads(1)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    stock = load_module('prefill_plan_stock', Path('original.py'))
    os.environ['DEEPINFER_TASK18_REUSE_PACKED_MLA_PLAN'] = '1'
    reuse = load_module('prefill_plan_candidate', Path('candidate.py'))
    results = []
    for rows in (512, 2048):
        query, key, indices, scale, sink, _ = case(rows, 64, 640, 16384, False, 'npu:0', 1948+rows)
        indices = indices.squeeze(1)
        lengths = torch.full((rows,), 640, dtype=torch.int32, device=query.device)
        lengths[::3] = 431
        lengths[::11] = 0
        indices[::19, 1] = -1
        inputs = (query, key, indices, scale, sink, lengths)
        reordered = (query.flip(0), key, indices.flip(0), scale, sink, lengths.flip(0))
        expected = [stock.prefill_packed_if_supported(*args) for args in (inputs, reordered)]
        torch.npu.synchronize()
        plan_dict = reuse._shared_prefill_plans(query)
        if plan_dict is None:
            raise ValueError('The eager stream did not enable plan reuse')
        previous = torch.npu.get_sync_debug_mode()
        torch.npu.set_sync_debug_mode(2)
        try:
            first = reuse.prefill_packed_if_supported(*inputs)
            before = plan_dict[(320, 64, 512)]
            second = reuse.prefill_packed_if_supported(*reordered)
            if plan_dict[(320, 64, 512)] is not before:
                raise ValueError('The second call did not reuse the original plan')
        finally:
            torch.npu.set_sync_debug_mode(previous)
        torch.npu.synchronize()
        equal(expected[0], first)
        equal(expected[1], second)
        results.append({'rows': rows, 'same_plan_for_distinct_lengths': True, 'bitwise_equal_output_and_lse': True,
                        'strict_sync_guard': 'passed',
                        'stock_timing': event_time(lambda: stock.prefill_packed_if_supported(*inputs)),
                        'reuse_timing': event_time(lambda: reuse.prefill_packed_if_supported(*inputs))})
    print(json.dumps({'runtime_cases': results, 'scope': 'Single-logical-device Packed Prefill operator probe.'}, indent=2))


if __name__ == '__main__':
    main()
