"""Check EP16 native MegaMoE for the 1017 target and DSpark draft shapes."""

import argparse
from functools import partial
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

import probe_sglang_mega_moe as fixture
from probe_xllm_fused_ep import HIDDEN, INTERMEDIATE, route, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=int, choices=(16,), required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    assert torch.npu.device_count() == args.world
    torch.npu.set_device(rank)
    torch.set_num_threads(1)
    torch.npu.config.allow_internal_format = True
    device = torch.device("npu", rank)
    provider = import_module("cann_ops_transformer.ops.mc2.mega_moe.mega_moe")
    provider_file = Path(provider.__file__)
    assert sha256(provider_file.read_bytes()).hexdigest() == "13820e696876bc955c1bc09932264b06eae6fbb29c953347143040599fb05473"
    assert "/cann-9.2.0/" not in Path("/proc/self/maps").read_text()
    dist.init_process_group("hccl")
    try:
        assert dist.get_world_size() == args.world
        ready = torch.ones(1, dtype=torch.int32, device=device)
        dist.all_reduce(ready)
        assert ready.item() == args.world
        for model, experts, top_k, maximum, geometries in (
            ("dspark", 128, 3, 128, ((4, True), (20, True))),
            ("target", 400, 6, 2048, ((20, True), (2048, False))),
        ):
            local = experts // args.world
            fixture.route = partial(route, top_k=top_k)
            fixture.TOP_K = top_k
            with torch.inference_mode():
                up, down, s1, s2 = weights(rank, device, nz=True, local_experts=local)
                banks = (
                    list(up.unbind()), list(down.unbind()),
                    list(s1.reshape(local, 2 * INTERMEDIATE).unbind()),
                    list(s2.reshape(local, HIDDEN).unbind()),
                )
                context = provider.get_symm_buffer_for_mega_moe(
                    dist.group.WORLD, experts, maximum, top_k, HIDDEN, INTERMEDIATE,
                    dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
                )
                try:
                    for rows, capture in geometries:
                        result = fixture.check_geometry(
                            provider.mega_moe, context, rank, args.world, device,
                            rows, banks, {}, capture_graph=capture,
                        )
                        print(json.dumps({
                            "model_path": model, "experts": experts, "top_k": top_k, **result,
                        }), flush=True)
                finally:
                    context.destroy()
            del banks, up, down, s1, s2
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
