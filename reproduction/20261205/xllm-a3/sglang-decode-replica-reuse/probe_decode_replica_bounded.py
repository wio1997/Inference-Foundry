"""Check the pinned SGLang replica map and compare two routing graphs on A3."""

from argparse import ArgumentParser
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import json
import sys

import torch
import torch_npu
from decode_replica_capacity import coalesce_without_peak_growth
from sglang.srt.hardware_backend.npu.utils import init_npu_backend
import sglang.srt.layers.dp_attention as dp_attention


def load(path):
    spec = spec_from_file_location("task18_replica_dispatch", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def capture(module, input_ids, info, reuse):
    module._REUSE_DECODE_REPLICA = reuse
    for _ in range(3):
        module.topk_ids_logical_to_physical(input_ids, info)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = module.topk_ids_logical_to_physical(input_ids, info)
    return graph, out


def case(module, info, inverse, name, ids):
    captures = [capture(module, ids, info, reuse) for reuse in (False, True)]
    durations = [[], []]
    experts = [[], []]
    maxima = [[], []]
    for repeat in range(16):
        for arm in ([0, 1] if repeat % 2 == 0 else [1, 0]):
            graph, out = captures[arm]
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            durations[arm].append(start.elapsed_time(end))
            assert torch.equal(inverse[out.long()], ids)
            indices = out.cpu().flatten().tolist()
            experts[arm].append(len(set(indices)))
            maxima[arm].append(max(Counter(index // 25 for index in indices).values()))
    return {
        "case": name,
        "rows": ids.shape[0],
        "graph_median_ms": [median(group) for group in durations],
        "distinct_physical_experts_median": [median(group) for group in experts],
        "max_routes_to_one_ep_rank_median": [median(group) for group in maxima],
        "all_logical_experts_match": True,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("placement", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    init_npu_backend()
    module = load(args.candidate)
    module.get_parallel = lambda: SimpleNamespace(moe_ep_rank=3)
    dp_attention.get_is_extend_in_batch = lambda: False
    placed = json.loads(args.placement.read_text())["physical_to_logical_map"][0]
    assert len(placed) == 400
    by_expert = [[i for i,x in enumerate(placed) if x == k] for k in range(384)]
    width = max(map(len, by_expert))
    assert all(by_expert)
    device = "npu"
    inverse = torch.tensor(placed, dtype=torch.int32, device=device)
    info = SimpleNamespace(
        ep_dispatch_algorithm="dynamic",
        num_physical_experts=400,
        rank_invariant=False,
        partial_logical_to_all_physical_map=torch.tensor(
            [copies + [copies[0]] * (width-len(copies)) for copies in by_expert],
            dtype=torch.int32, device=device,
        ),
        partial_logical_to_all_physical_map_num_valid=torch.tensor(
            list(map(len, by_expert)), dtype=torch.int32, device=device,
        ),
    )
    hot = [k for k, copies in enumerate(by_expert) if len(copies)>1][:6]
    cold = [k for k, copies in enumerate(by_expert) if len(copies)==1]
    cases = []
    for rows in (5, 20):
        cases.extend((
            ("repeated_replicated", [hot[:] for _ in range(rows)]),
            ("mixed_repeated_and_unique", [hot[:2]+cold[4*i:4*i+4] for i in range(rows)]),
            ("no_duplicates", [cold[6*i:6*i+6] for i in range(rows)]),
        ))
    matched, unchanged = 0, 0
    module._REUSE_DECODE_REPLICA = False
    for _, values in cases:
        logical = torch.tensor(values, dtype=torch.int32, device=device)
        flat = logical.flatten()
        for _ in range(12):
            original = module.topk_ids_logical_to_physical(logical, info).flatten()
            original_cpu = original.cpu().tolist()
            logical_cpu = flat.cpu().tolist()
            consensus = {}
            compact = [consensus.setdefault(lid, pid) for lid, pid in zip(logical_cpu, original_cpu, strict=True)]
            peak = lambda ids: max(Counter(i//25 for i in ids).values())
            expected = compact if peak(compact) <= peak(original_cpu) else original_cpu
            result = coalesce_without_peak_growth(flat, original).cpu().tolist()
            assert result == expected and peak(result) <= peak(original_cpu)
            if compact != original_cpu:
                if expected == compact:
                    matched += 1
                else:
                    unchanged += 1
    assert matched > 0 and unchanged > 0
    print(json.dumps({"accepted_nontrivial": matched, "rejected_peak_growth": unchanged, "reference_exact": True}), flush=True)
    records = []
    for name, values in cases:
        record = case(module, info, inverse, name, torch.tensor(values,dtype=torch.int32,device=device))
        print(json.dumps(record), flush=True)
        records.append(record)
    Path("replica-bounded-device.json").write_text(json.dumps(records, indent=2)+"\n")


if __name__ == "__main__":
    main()
