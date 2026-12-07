"""Compare query broadcast with the original packed Prefill entry point."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_mla(query, *, ori_kv, seqused_ori_kv, softmax_scale, **keywords):
    batch = query.shape[0]
    assert keywords["cu_seqlens_q"].tolist() == list(range(batch + 1))
    assert keywords["ori_block_table"].flatten().tolist() == list(range(batch))
    keys = ori_kv.squeeze(2).float()
    logits = torch.einsum("bhd,btd->bht", query.float(), keys) * softmax_scale
    outside = torch.arange(keys.shape[1])[None, :] >= seqused_ori_kv[:, None]
    logits.masked_fill_(outside[:, None, :], float("-inf"))
    result = torch.einsum("bht,btd->bhd", logits.softmax(-1), keys).to(query.dtype)
    return result, logits.logsumexp(-1)


class CpuTorch:
    ops = SimpleNamespace(_C_ascend=SimpleNamespace(npu_sparse_flash_mla_metadata=lambda *a, **k: None,
                                                   npu_sparse_flash_mla=fake_mla))

    def __getattr__(self, name):
        return getattr(torch, name)


def time_npu(step):
    result = []
    step()
    torch.npu.synchronize()
    for _ in range(5):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        end.synchronize()
        result.append(start.elapsed_time(end))
    return {"median_ms": median(result), "samples_ms": result}


def peak_npu(step):
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    initial = torch.npu.memory_allocated()
    output = step()
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated() - initial
    del output
    return peak


def check_tensor_expansion(device, measure):
    for rows in (1, 31, 64):
        data = torch.randn((rows, 512, 64), dtype=torch.float32).to(torch.bfloat16).to(device)
        for query in (data.transpose(1, 2), data.transpose(1, 2).contiguous()):
            def original():
                return query.repeat_interleave(5, dim=0)

            def broadcast():
                return query.unsqueeze(1).expand(-1, 5, -1, -1).contiguous().view(rows * 5, 64, 512)

            reference, candidate = original(), broadcast()
            assert candidate.is_contiguous()
            assert torch.equal(reference.cpu(), candidate.cpu())
            if measure:
                print(json.dumps({"input_shape": list(query.shape), "input_contiguous": query.is_contiguous(),
                                  "copies": 5, "exact": True, "reference": time_npu(original),
                                  "candidate": time_npu(broadcast)}), flush=True)


def check_pair(reference, candidate, device, rows, heads, dim, use_sink):
    query = torch.randn((rows, heads, dim)).to(torch.bfloat16).to(device)
    capacity = 65536 if rows >= 2048 else 4096
    key = torch.randn((capacity, 1, dim)).to(torch.bfloat16).to(device)
    indices = torch.randint(-2, capacity + 2, (rows, 640), dtype=torch.int32).to(device)
    indices[::7].fill_(-1)
    lengths = torch.arange(rows, device=device, dtype=torch.int32) % 128 + 513
    lengths[::11].fill_(0)
    sink = torch.randn(heads).to(device) if use_sink else None
    args = query, key, indices, dim ** -0.5, sink, lengths
    if device == "npu:0":
        previous = torch.npu.get_sync_debug_mode()
        torch.npu.set_sync_debug_mode(2)
        try:
            prev, new = reference(*args), candidate(*args)
        finally:
            torch.npu.set_sync_debug_mode(previous)
    else:
        prev, new = reference(*args), candidate(*args)
    for actual, expected in zip(new, prev):
        assert torch.equal(actual.cpu(), expected.cpu())
    result = {"rows": rows, "heads": heads, "dim": dim, "sink": use_sink, "exact_output_and_lse": True}
    if device == "npu:0":
        result["reference"] = time_npu(lambda: reference(*args))
        result["candidate"] = time_npu(lambda: candidate(*args))
        result["reference_peak_extra_bytes"] = peak_npu(lambda: reference(*args))
        result["candidate_peak_extra_bytes"] = peak_npu(lambda: candidate(*args))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--device", choices=("cpu", "npu:0"), default="cpu")
    parser.add_argument("--expansion-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(28417)
    reference = load(args.original, "packed_reference")
    candidate = load(args.candidate, "packed_candidate")
    if args.device == "cpu":
        reference.torch = candidate.torch = CpuTorch()
        cases = [(65, 4, 16, False), (130, 4, 16, True)]
    else:
        import torch_npu  # noqa: F401

        if not args.expansion_only:
            import vllm_ascend.vllm_ascend_C  # noqa: F401

        assert torch.npu.device_count() == 1
        torch.npu.set_device(0)
        cases = [(515, 64, 512, False), (2048, 64, 512, True)]
    with torch.inference_mode():
        check_tensor_expansion(args.device, args.device == "npu:0" and args.expansion_only)
        if not args.expansion_only:
            for case in cases:
                print(json.dumps(check_pair(reference.packed_dense_attention, candidate.packed_dense_attention,
                                           args.device, *case)), flush=True)
