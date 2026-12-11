"""Check the calibrated tile prefix on the pinned 910C Torch/Triton stack."""

import json
from statistics import median

import torch
import torch_npu

from fuseep_same_dp_replicas import _launch


def cpu_expected(ids, active, source, first, second, first_bp, both_bp):
    result = ids.copy()
    for begin in range(0, len(ids), 1024):
        positions = [i for i in range(begin, min(begin + 1024, len(ids))) if active[i // 6] and ids[i] == source]
        one = len(positions) * first_bp // 10000
        both = len(positions) * both_bp // 10000
        for i in positions[:one]:
            result[i] = first
        for i in positions[one:both]:
            result[i] = second
    return result


def main():
    torch_npu.npu.set_device(0)
    source, first, second = 100, 125, 150
    assignments = (1000, 3500)
    markers = [100 if i % 13 < 7 else 200 + i % 20 for i in range(2048 * 6)]
    active = [i % 11 != 0 for i in range(2048)]
    data = torch.tensor(markers, dtype=torch.int32, device="npu").reshape(2048, 6)
    mask = torch.tensor(active, dtype=torch.bool, device="npu")
    ids = data.clone()
    for first_bp, both_bp in (assignments, (0, 10000), (0, 0), (3500, 3500)):
        ids.copy_(data)
        _launch(ids, mask, source, first, second, first_bp, both_bp)
        assert ids.cpu().flatten().tolist() == cpu_expected(markers, active, source, first, second, first_bp, both_bp)
    timings = {"copy": [], "copy_and_remap": []}
    for mode in ("copy", "copy_and_remap", "copy_and_remap", "copy", "copy_and_remap", "copy", "copy", "copy_and_remap"):
        torch.npu.synchronize()
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        begin.record()
        for _ in range(128):
            ids.copy_(data)
            if mode == "copy_and_remap":
                _launch(ids, mask, source, first, second, *assignments)
        end.record()
        end.synchronize()
        timings[mode].append(begin.elapsed_time(end) * 1000 / 128)
    print(json.dumps({"scope": "One 910C rank, 12288 route slots and verified tile rounding/mask semantics.",
                      "numeric_variants": 4, "all_output_exact": True,
                      "device_us_per_window": timings, "median_device_us": {k: median(v) for k, v in timings.items()}}))


if __name__ == "__main__":
    main()
