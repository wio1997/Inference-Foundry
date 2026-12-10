"""Compare the A3 sampler bitwise with and without inactive radix launches."""

import importlib.util
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from deepinfer.model_executor.layers.tilelang_ops.asc910c.fused_sample import fused_sample_tl


VOCAB = 129_280


def current_candidate():
    name = "deepinfer.model_executor.layers.tilelang_ops.asc910c.task18_unfiltered_sampler"
    path = Path("unfiltered_sampler.py").resolve(strict=True)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fused_sample_tl


def clock(arms):
    times = [[], []]
    for i in (0, 1, 1, 0):
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        begin.record()
        for _ in range(16):
            arms[i]()
        end.record()
        end.synchronize()
        times[i].append(begin.elapsed_time(end) / 16)
    return times


def case(rows, reference, candidate, *, filtered, device):
    rng = torch.Generator().manual_seed(1951 + rows)
    target = torch.randn(rows, VOCAB, generator=rng)
    target[:, 0] = -torch.inf
    target[::3, 111:113] = 6.0
    draft = torch.randn(rows, VOCAB, generator=rng).log_softmax(-1)
    temperatures = torch.tensor([1.e-5, .3, 1.0]).repeat((rows + 2) // 3)[:rows]
    top_p = torch.full((rows,), .90 if filtered else 1.0, dtype=torch.float32)
    top_k = torch.full((rows,), 80 if filtered else -1, dtype=torch.int32)
    draft_ids = torch.randint(1, VOCAB, (rows,), generator=rng, dtype=torch.int32)
    draft_ids[::4] = -1
    seeds = torch.arange(rows, dtype=torch.int64).add(7001).to(torch.uint64)
    positions = torch.arange(rows, dtype=torch.int32).add(51)
    access = torch.arange(rows - 1, -1, -1, dtype=torch.int32)
    verify = torch.arange(rows) % 5 != 0
    actual = tuple(x.to(device) for x in (target, temperatures, top_p, top_k, positions, seeds, verify, draft, access, draft_ids))
    logits, temps, ps, ks, pos, seed, check, draft_lp, read, ids = actual

    def outputs():
        return (
            torch.empty_like(logits),
            torch.empty(rows, dtype=torch.int32, device=device),
            torch.empty(rows, dtype=torch.bool, device=device),
            torch.empty(rows, dtype=torch.float32, device=device),
            torch.empty(rows, dtype=torch.float32, device=device),
            torch.empty((rows, 2), dtype=torch.float32, device=device),
        )

    def call(kernel, values):
        lp, token, accepted, draft_selected, accept_probs, lse = values
        kernel(logits, temps, ps, ks, pos, seed, check, lp, token,
               draft_lp, read, ids, accepted, draft_selected, accept_probs, 0, lse)

    a, b = outputs(), outputs()
    operations = [lambda: call(reference, a), lambda: call(candidate, b)]
    for run in operations:
        run()
    torch.npu.synchronize()
    for before, after in zip(a, b, strict=True):
        bits = torch.int32 if before.dtype == torch.float32 else before.dtype
        assert torch.equal(before.view(bits), after.view(bits)), f"Sampling changed for {rows=} {filtered=}"
    abba = clock(operations)
    return {"rows": rows, "vocab": VOCAB, "filtered_fallback": filtered, "bitwise_equal": True,
            "abba_ms": abba, "stream_ms": [median(t) for t in abba]}


@torch.inference_mode()
def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    device = torch.device("npu", 0)
    reference = fused_sample_tl(VOCAB, True, True)
    tested = current_candidate()
    for filtered, shapes in ((False, (5, 10, 20, 40)), (True, (20,))):
        candidate = tested(VOCAB, True, True, unfiltered=not filtered)
        for rows in shapes:
            print(json.dumps(case(rows, reference, candidate, filtered=filtered, device=device)), flush=True)


if __name__ == "__main__":
    main()
