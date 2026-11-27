"""Bounded actual-model comparison before the first formal request."""
import json
import os
from pathlib import Path
import torch

DIRECTORY=os.environ.get('SGLANG_QLI_LOCAL_WARM_VALIDATION')
_VERIFIED={}

def needs_check(ratio):
    return bool(DIRECTORY and ratio not in _VERIFIED)

def verify(ratio,mode,new_indices,old_indices,new_lengths,old_lengths,new_candidates,old_candidates):
    from sglang.srt.runtime_context import get_parallel
    rank=get_parallel().tp_rank
    assert rank in range(16)
    assert torch.equal(new_indices,old_indices),('QLI actual warmup indices',rank,ratio,mode)
    if new_lengths is not None:
        assert old_lengths is not None and torch.equal(new_lengths,old_lengths),('QLI actual warmup lengths',rank,ratio,mode)
    if mode==1:
        assert new_candidates is not None and old_candidates is not None
        assert torch.equal(new_candidates,old_candidates),('QLI actual warmup candidates',rank,ratio)
    _VERIFIED[ratio]={'mode':mode,'indices_exact':True,'lengths_checked':new_lengths is not None,
                     'candidates_checked':mode==1,'rows':new_indices.shape[0]}
    path=Path(DIRECTORY)/f'worker_{os.getpid()}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps({'pid':os.getpid(),'tp_rank':rank,'ratios':_VERIFIED},indent=2)+'\n')
    t.replace(path)
