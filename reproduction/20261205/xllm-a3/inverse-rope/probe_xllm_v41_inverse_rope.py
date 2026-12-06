"""Retest forward and inverse in-place tiles with the same stock RoPE."""

import argparse
import ast
import json
from pathlib import Path

import torch

from v41_query_rope import try_apply_query_rope_


def load_stock(path):
    tree = ast.parse(path.read_text())
    (func,) = (n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="apply_interleaved_rope")
    env = {"torch":torch}
    exec(compile(ast.Module(body=[func],type_ignores=[]),str(path),"exec"),env)
    return env["apply_interleaved_rope"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock",type=Path)
    parser.add_argument("--npu",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.npu:
        import torch_npu
        assert torch.npu.device_count()==1
        torch.npu.set_device(0)
    device="npu:0" if args.npu else "cpu"
    stock=load_stock(args.stock)
    gen=torch.Generator().manual_seed(6822153)
    cases=[]
    sizes=(1025,14464) if args.npu else (513,1025,2051)
    for rows in sizes:
        q=torch.empty((rows,16,512),dtype=torch.bfloat16)
        for part in q.split(256):
            part.copy_(torch.randn(part.shape,generator=gen))
        q=q.to(device)
        phase=torch.randn((rows+3,32),generator=gen)
        cache=torch.cat((phase.cos(),phase.sin()),dim=-1).to(device)
        indices=torch.randperm(rows+3,generator=gen)[:rows].reshape(-1,1).to(device)
        for inverse in (False,True):
            expected=stock(q,indices,cache,inverse=inverse)
            actual=q.clone()
            assert try_apply_query_rope_(actual,indices,cache,stock,inverse=inverse)
            same=torch.equal(expected,actual)
            cases.append({"rows":rows,"inverse":inverse,"all_values_equal":same})
            assert same
            del expected,actual
        wrong=q.transpose(1,2)
        assert not try_apply_query_rope_(wrong,indices,cache,stock,inverse=True)
    print(json.dumps({"device":device,"controls":cases,"noncontiguous_left_to_stock":True}),flush=True)


if __name__=="__main__":
    main()
