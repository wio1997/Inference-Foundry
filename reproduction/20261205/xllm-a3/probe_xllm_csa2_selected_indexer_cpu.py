import ast,json
from pathlib import Path
import torch

torch.set_num_threads(2)
names={"_selected_indexer_picks","_indexer_score","_picked_row_mask","_expand_candidate_pool"}
def load(p):
 tree=ast.parse(Path(p).read_bytes())
 body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
 scope={"torch":torch}
 exec(compile(ast.Module(body=body,type_ignores=[]),p,"exec"),scope)
 return scope

a=load("/test/original.py")
b=load("/test/candidate/xllm/python/attention/csa2_attention.py")
g=torch.Generator().manual_seed(9983)
n=4096
k=torch.randn((n,128),generator=g).to(torch.bfloat16)
q=torch.randn((11,32,128),generator=g).to(torch.bfloat16)
weights=torch.randn((11,32),generator=g).to(torch.bfloat16)
q[2].zero_()
ids=torch.stack([torch.randperm(n//8,generator=g)[:64] for _ in range(11)]).to(torch.int32)
ids[:,0]=-1
visible=torch.tensor([0,5,4096,4095,700,728,1205,1410,2048,3072,3510])
score=a["_indexer_score"](q,k,weights,reuse_score=True)
valid=a["_expand_candidate_pool"](ids,n,8)&(torch.arange(n)<visible[:,None])
score.masked_fill_(~valid,float("-inf"))
idx=torch.argsort(score,dim=-1,descending=True,stable=True)[:,:32]
expected=torch.where(torch.isfinite(score.gather(-1,idx)),idx+128,-1).sort(dim=-1).values.to(torch.int32)
actual=b["_selected_indexer_picks"](q,k,weights,ids,visible,8,32,128).sort(dim=-1).values
torch.testing.assert_close(actual,expected,rtol=0,atol=0)
print(json.dumps({"cpu_valid_topk_exact":True,"rows":len(visible),"includes_empty_and_tie":True}))
