"""Compare current expert histogram with direct owner counting on 910C."""

import json
from statistics import median

import torch
import torch_npu

from fuseep_owner_counts import owner_counts


def expert_histogram(ids, active):
    hist = torch.zeros(400, dtype=torch.int32, device=ids.device)
    votes = active.unsqueeze(-1).expand_as(ids).reshape(-1).to(torch.int32)
    hist.scatter_add_(0, ids.reshape(-1).long(), votes)
    return hist.reshape(16, 25).sum(dim=1)


def duration(operations):
    results = [[], []]
    for index in (0, 1, 1, 0):
        operation = operations[index]
        for _ in range(3):
            operation()
        torch.npu.synchronize()
        for _ in range(5):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(12):
                operation()
            end.record()
            end.synchronize()
            results[index].append(start.elapsed_time(end) / 12)
    return [median(values) for values in results]


def check(rows, kind):
    gen = torch.Generator().manual_seed(1129 + rows)
    ids = torch.randint(0, 400, (rows, 6), generator=gen, dtype=torch.int32)
    active = torch.rand(rows, generator=gen) > 0.25
    if kind == "skew":
        ids[:, :4] %= 25
    expected = expert_histogram(ids, active)
    device_ids, device_mask = ids.npu(), active.npu()
    operations = (lambda: expert_histogram(device_ids, device_mask).amax(),
                  lambda: owner_counts(device_ids, device_mask)[:16].amax())
    before = expert_histogram(device_ids, device_mask).cpu()
    after = owner_counts(device_ids, device_mask).cpu()
    assert torch.equal(expected, before) and torch.equal(before, after[:16])
    assert after[16].item() == 0
    baselines = duration(operations) if rows else []
    return {"rows": rows, "distribution": kind, "exact": True,
            "local_count_and_max_median_ms": baselines, "communication_excluded": True}


if __name__ == "__main__":
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    with torch.inference_mode():
        invalid = torch.tensor([[-1, 400, 1, 79, 0, 2], [500, -7, 0, 0, 0, 0]], dtype=torch.int32)
        flags = torch.tensor([True, False])
        answer = owner_counts(invalid.npu(), flags.npu()).cpu()
        assert answer.tolist() == [3, 0, 0, 1] + [0] * 12 + [2]
        for rows, kinds in ((0, ("uniform",)), (1, ("uniform",)), (512, ("uniform",)),
                            (2048, ("uniform", "skew")), (8192, ("uniform", "skew"))):
            for kind in kinds:
                print(json.dumps(check(rows, kind)), flush=True)
