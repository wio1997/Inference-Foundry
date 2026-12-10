"""Check plan reuse, stream isolation and clocked native Prefill output."""

from hashlib import sha256
import json
from pathlib import Path

import torch
import torch_npu

from probe_deepinfer_packed_prefill_fused_merge import inputs, load, time_arms


def verify(control, candidate, args):
    a = control.prefill_packed_if_supported(*args)
    b = candidate.prefill_packed_if_supported(*args)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@torch.inference_mode()
def main():
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    assert torch.npu.device_count() == 1
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    old, new = load("original"), load("candidate")
    for rows in (515, 2048):
        args = inputs(rows, device)
        verify(old, new, args)
        key, _, first = new._PLAN_LOCAL.entry
        initial = {k: id(v) for k, v in first.items()}
        assert any(k[0] == "packed_mla" for k in initial)
        changed_lengths = args[-1].flip(0)
        verify(old, new, (*args[:-1], changed_lengths))
        assert {k: id(v) for k, v in new._PLAN_LOCAL.entry[2].items()} == initial
        operations = [lambda module=module: module.prefill_packed_if_supported(*args) for module in (old, new)]
        result = time_arms(operations)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            verify(old, new, args)
            assert new._PLAN_LOCAL.entry[0] != key
            assert new._PLAN_LOCAL.entry[2] is not first
        stream.synchronize()
        print(json.dumps({"rows": rows, **result, "exact_output_and_lse": True,
                          "reuse_with_changed_lengths": True, "isolated_by_stream": True,
                          "candidate_sha256": sha256(Path("candidate.py").read_bytes()).hexdigest()}), flush=True)


if __name__ == "__main__":
    main()
