"""Validate the combined two-wave counter in the actual wide48 EP16 dispatch."""

import argparse
import ast
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

import probe_wide48_runtime_owner as runtime
from fuseep_owner_counts_two_waves import two_wave_owner_counts


def install_counter(version, shared_groups):
    original = runtime.source_functions

    def source_functions(path):
        scope = original(path)
        scope["_histogram_groups"] = shared_groups
        if version == "combined":
            text = path.read_text()
            first = """    local = [
        owner_counts(ids[part].contiguous(), active[part].contiguous())
        if active[part].numel() else torch.zeros(17, dtype=torch.int32, device=x.device)
        for part in slices
    ]
    counts = torch.stack(local)
"""
            assert text.count(first) == 1
            updated = text.replace(first,"    counts = two_wave_owner_counts(ids, active)\n")
            function, = (node for node in ast.parse(updated).body
                         if isinstance(node,ast.FunctionDef) and node.name=="_run_wide_prefill")
            scope["two_wave_owner_counts"] = two_wave_owner_counts
            exec(compile(ast.Module(body=[function],type_ignores=[]),path.as_posix(),"exec"),scope)
        return scope

    runtime.source_functions = source_functions
    return original


def trial(path,device,rank,comm,case):
    shared_groups = {}
    results = {}
    for stage, version in (("existing_first","existing"),("combined","combined"),("existing_repeat","existing")):
        save = install_counter(version,shared_groups)
        try:
            results[stage] = runtime.compare(path,device,rank,comm,case)
        finally:
            runtime.source_functions = save
    check = results["combined"]
    assert all(result["device_storage_bits_equal_to_precounted"] for result in results.values())
    assert all((result["runtime_received"],result["runtime_dispatch"]) ==
               (check["runtime_received"],check["runtime_dispatch"]) for result in results.values())
    return {"rank":rank,"case":case,"production_source_sha256":runtime.SOURCE_SHA,
            "actual_local_rows":check["rows"],"actual_owner_capacity":check["runtime_received"],
            "dispatch_capacities":check["runtime_dispatch"],"all_output_storage_bits_equal":True,
            "host_samples_ms":{arm:res["synchronized_host_ms"]["runtime_counts_and_dispatch"]
                               for arm,res in results.items()}}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("binding","provider","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--case",type=int,choices=(1,2),required=True)
    a=p.parse_args()
    rank=int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == runtime.EP and torch.npu.device_count() == runtime.EP
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    torch_npu.npu.config.allow_internal_format=True
    device=torch.device("npu",rank)
    root=Path(__file__).resolve().parent
    assert sha256((root/"fuseep_owner_counts.py").read_bytes()).hexdigest()==runtime.OWNER_COUNT_SHA
    torch.ops.load_library(str(a.binding))
    assert Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve()==a.provider.resolve()
    dist.init_process_group("hccl",timeout=timedelta(seconds=150))
    try:
        comm=dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
        with torch.inference_mode():
            outcome=trial(root/"production_fuseep_dsv41.py",device,rank,comm,a.case)
        outcome.update(binding_sha256=sha256(a.binding.read_bytes()).hexdigest(),
                       provider_sha256=sha256(a.provider.read_bytes()).hexdigest())
        target=a.output/f"case-{a.case}-rank-{rank:02d}.json"
        tmp=target.with_suffix(".json.next")
        tmp.write_text(json.dumps(outcome,indent=2,allow_nan=False)+"\n")
        tmp.replace(target)
        dist.barrier()
    finally:
        dist.destroy_process_group()
