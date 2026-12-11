import ast,sys
from pathlib import Path
from types import SimpleNamespace as NS
import torch
tree=ast.parse(Path("/model.py").read_text())
cls,=(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="DSparkAttention")
f,=(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="forward")
i,=(i for i,n in enumerate(f.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="use_fp32_wire" for t in n.targets))
code=compile(ast.Module(body=f.body[i:i+3],type_ignores=[]),"staged_mtp0.py","exec")
calls=[]
state={"sp":False,"skip":False}
def reduce(output):
    calls.append(("reduce",output.dtype))
    return output*4
def linear(value,skip_all_reduce):
    calls.append(("linear",skip_all_reduce))
    return (value if skip_all_reduce else value*4),None
linear.reduce_results=linear.use_dp_attention_reduce=True
torch.distributed.get_rank=lambda:0
sys.modules["sglang.srt.layers.dp_attention"]=NS(attn_tp_all_reduce=reduce)
sys.modules["sglang.srt.layers.moe.utils"]=NS(should_skip_mlp_all_reduce=lambda:state["skip"])
sys.modules["sglang.srt.runtime_context"]=NS(get_forward=lambda:NS(sp_active=state["sp"]))
owner=NS(layer_id=0,wo_b=linear,attn_tp_size=4)
def run(rows,layer=0,verify=True,defer=False):
    owner.layer_id=layer
    inp=torch.ones((rows,8),dtype=torch.bfloat16)
    ctx=dict(_is_npu=True,self=owner,value=inp,torch=torch,defer_all_reduce=defer,
             forward_batch=NS(forward_mode=NS(is_target_verify=lambda:verify)))
    calls.clear()
    exec(code,ctx)
    assert torch.equal(ctx["out"],inp if defer else inp*4) and ctx["out"].dtype==torch.bfloat16
    return calls[:]
for rows in (4,8,12,16):
    assert run(rows)==[("linear",True),("reduce",torch.float32)]
for args in ((20,), (4,1), (4,0,False)):
    assert run(*args)==[("linear",False)]
assert run(4,defer=True)==[("linear",True)]
for key in state:
    state[key]=True
    assert run(4)==[("linear",False)]
    state[key]=False
print("Actual staged MTP0 selector: 4 exact FP32 shapes, 6 old branches")
