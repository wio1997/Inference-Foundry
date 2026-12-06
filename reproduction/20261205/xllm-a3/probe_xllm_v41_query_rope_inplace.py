"""Check the shipped eager query RoPE against the original xLLM operator."""

import argparse
import ast
import json
from pathlib import Path
import statistics

import torch

from v41_query_rope import try_apply_query_rope_


def baseline_from(path):
    source = ast.parse(path.read_text())
    (method,) = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "apply_interleaved_rope"]
    namespace = dict(torch=torch)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["apply_interleaved_rope"]


def make_query(rows, heads, width, device, generator):
    host = torch.empty((rows,heads,width),dtype=torch.bfloat16)
    for part in host.split(256):
        part.copy_(torch.randn(part.shape,generator=generator))
    return host.to(device)


def report(rows, heads, width, device, baseline, generator, cache_dtype):
    phase = torch.randn((16384,32), generator=generator, dtype=torch.float32).mul_(0.75)
    cache = torch.cat((phase.cos(),phase.sin()),dim=-1).to(device, dtype=cache_dtype).contiguous()
    positions = torch.randperm(16384,generator=generator)[:rows].to(device)
    q = make_query(rows,heads,width,device,generator)
    candidate = q.clone()
    expected = baseline(q,positions,cache)
    assert try_apply_query_rope_(candidate,positions,cache,baseline)
    assert torch.equal(candidate[..., :-64],q[..., :-64])
    difference = (candidate[..., -64:] != expected[..., -64:])
    raw = float((candidate[..., -64:].float()-expected[..., -64:].float()).abs().max().cpu())
    exact = not bool(difference.any().cpu())
    result = {"rows":rows,"heads":heads,"width":width,"table_dtype":str(cache.dtype),
              "preserved_non_rotary_prefix":True,"exact_bf16":exact,"max_abs":raw}
    print(json.dumps(result),flush=True)
    assert exact
    del expected,difference,candidate

    if rows < 8192:
        return

    def sample(candidate_path):
        measurements = []
        for _ in range(4):
            working = q.clone()
            torch.npu.synchronize()
            before = torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
            start,end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            if candidate_path:
                assert try_apply_query_rope_(working,positions,cache,baseline)
            else:
                result = baseline(working,positions,cache)
            end.record()
            torch.npu.synchronize()
            measurements.append((start.elapsed_time(end), torch.npu.max_memory_allocated()-before))
            if not candidate_path:
                del result
            del working
        return {"median_ms":statistics.median(ms for ms,_ in measurements),
                "peak_extra_bytes":max(peak for _,peak in measurements)}

    result.update({"original":sample(False),"inplace":sample(True)})
    print(json.dumps(result),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("--npu",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    baseline = baseline_from(args.baseline)
    gen = torch.Generator().manual_seed(64152)
    if args.npu:
        import torch_npu
        assert torch.npu.device_count()==1
        torch.npu.set_device(0)
        for rows,heads,width,cache_dtype in ((13,16,512,torch.bfloat16),(1025,16,512,torch.float32),
                                              (14464,16,512,torch.float32)):
            report(rows,heads,width,"npu:0",baseline,gen,cache_dtype)
    else:
        q = make_query(4,16,512,"cpu",gen)
        pos = torch.arange(4)
        cache = torch.randn(4,64,generator=gen)
        before = q.clone()
        expected = baseline(q,pos,cache)
        assert not try_apply_query_rope_(q,pos,cache,baseline)
        assert torch.equal(q,before) and expected.shape==q.shape
        print(json.dumps({"cpu_fallback":True,"original_shape":list(expected.shape)}),flush=True)


if __name__ == "__main__":
    main()
