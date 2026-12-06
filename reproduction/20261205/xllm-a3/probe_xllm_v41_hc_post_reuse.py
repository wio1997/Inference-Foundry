"""Verify the patched HC epilogue's owned residual and row boundaries."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def load_methods(path, kernel):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if getattr(n, "name", None) == "DeepseekV41HyperConnection")
    methods = [n for n in cls.body if getattr(n, "name", None) in ("hc_post","hc_post_reuse_owned")]
    type_node = ast.ClassDef(name="HC",bases=[],keywords=[],body=methods,decorator_list=[],type_params=[])
    scope = {"torch":torch,"kernels":SimpleNamespace(hc_post=kernel)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[type_node],type_ignores=[])),
                 str(path),"exec"),scope)
    model = scope["HC"]()
    model.hc_mult = 4
    return model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    args=parser.parse_args()
    calls=[]

    def math_kernel(x,residual,post,comb):
        # Same orientation as the native ABI; no device claims for the stub.
        calls.append(x.shape[1])
        expanded=post.float().unsqueeze(-1)*x.float().unsqueeze(-2)
        mixed=torch.einsum("bskj,bskd->bsjd",comb.float(),residual.float())
        return (expanded+mixed).to(x.dtype)

    torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(642121)
    model=load_methods(args.source,math_kernel)
    checks=[]
    for rows, width, strided in ((0,5120,False),(511,5120,False),(513,5120,False),
                                  (3073,5120,False),(513,5120,True)):
        if strided:
            residual=torch.randn((rows,width,4),generator=gen).bfloat16().transpose(1,2)
        else:
            residual=torch.randn((rows,4,width),generator=gen).bfloat16()
        x=torch.randn((rows,width),generator=gen).bfloat16()
        post=torch.randn((rows,4),generator=gen)
        comb=torch.randn((rows,4,4),generator=gen)
        preserve=residual.clone()
        ref=model.hc_post(x,residual,post,comb)
        before=len(calls)
        output=model.hc_post_reuse_owned(x,residual,post,comb)
        same=torch.equal(ref,output)
        reuses=rows>512 and not strided
        assert same
        if reuses:
            assert output.data_ptr()==residual.data_ptr()
            assert max(calls[before:])<=512
        else:
            assert torch.equal(residual,preserve)
        checks.append({"rows":rows,"width":width,"strided":strided,"exact":same,
                       "reused_owned_residual":reuses,"kernel_rows":calls[before:]})
    print(json.dumps({"device":"cpu","native_kernel_mocked":True,"checks":checks}),flush=True)


if __name__=="__main__":
    main()
