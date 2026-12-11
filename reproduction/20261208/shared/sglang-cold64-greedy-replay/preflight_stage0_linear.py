import ast
from pathlib import Path
from types import SimpleNamespace as NS
import torch

tree=ast.parse(Path("/linear.py").read_text())
cls,=(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="RowParallelLinear")
method,=(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=="forward")
node,=(node for node in ast.walk(method) if isinstance(node,ast.If) and ast.unparse(node.test)=="self.use_dp_attention_reduce" and "stage_0_wo_b_partial" in ast.unparse(node))
block=compile(ast.Module(body=node.body,type_ignores=[]),"pre_reduce.py","exec")
def all_reduce(tensor):
    tensor.mul_(4)
    return tensor
out=torch.ones((4,16),dtype=torch.bfloat16)
entries=[]
self=NS(_task18_wo_b_snapshots=entries)
base=dict(self=self,output_parallel=out,get_parallel=lambda:NS(attn_tp_group=NS(all_reduce=all_reduce)))
exec(block,base)
assert len(entries)==1 and entries[0][0]=="stage_0_wo_b_partial"
assert torch.equal(entries[0][1],torch.ones_like(out)) and torch.equal(out,torch.full_like(out,4))
del self._task18_wo_b_snapshots
exec(block,base)
assert len(entries)==1 and torch.equal(out,torch.full_like(out,16))
print("Actual stage 0 linear branch: snapshot preserves all elements before in-place reduction and does not collect outside its scope")
