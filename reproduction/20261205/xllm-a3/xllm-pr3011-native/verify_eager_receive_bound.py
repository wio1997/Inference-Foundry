"""Verify a conservative A3 receive bound from the xLLM eager activity mask."""

import json


def receive_bound(execution, raw, tp, ep, cap, start, topk):
    """Maximum routes to any owner before inspecting expert IDs.

    This describes the measured DP4/TP4/EP16 eager layout. Each active row
    can contribute all of its TopK slots to a single destination.
    """
    assert tp * len(execution) == ep and len(execution) == len(raw)
    assert cap > 0 and start >= 0 and start % cap == 0 and topk > 0
    assert all(rows > 0 and 0 <= live <= rows for rows,live in zip(execution,raw))
    shard_sizes = [(rows + tp - 1) // tp for rows in execution]
    width = min(max(shard_sizes)-start,cap)
    assert width>0
    active = [sum(max(0,min(width, min(shard,max(0,live-t*shard))-start)) for t in range(tp))
              for live,shard in zip(raw,shard_sizes)]
    return {'physical_dispatch_rows_per_rank':width,'active_rows_by_dp':active,
            'rank_receive_bound':max(1,topk*sum(active)), 'default_rank_receive_bound':ep*cap*topk}


def reconstruct_mask(execution, raw, tp, cap, start):
    stride = max((n+tp-1)//tp for n in execution)
    width = min(cap,stride-start)
    active = []
    for count, live in zip(execution,raw):
        shard = (count+tp-1)//tp
        samples = []
        for rank in range(tp):
            structural = max(0,min(shard,count-rank*shard))
            valid = min(structural,max(0,live-rank*shard))
            samples.extend(i<valid for i in range(start,start+width))
        active.append(sum(samples))
    return active


if __name__ == '__main__':
    cases = [((4096,4096,4096,4096),(4096,4096,4096,4096)),
             ((8192,1,1,1),(8192,0,0,0)), ((8192,4100,17,1),(8017,4099,16,0)),
             ((8192,33,2048,1),(4097,32,2048,0)), ((1,1,1,1),(0,0,0,0))]
    results=[]
    for execution,raw in cases:
        for start in range(0,(max(execution)+3)//4,1024):
            row=receive_bound(execution,raw,4,16,1024,start,6)
            assert row['active_rows_by_dp']==reconstruct_mask(execution,raw,4,1024,start)
            assert row['rank_receive_bound'] <= row['default_rank_receive_bound']
            results.append({'execution_rows_by_dp':execution,'raw_rows_by_dp':raw,'wave_start':start,**row})
    print(json.dumps({'scope':'CPU proof for active routed slots. Native workspace sizing and correctness remain device checks.',
                      'cases':results},indent=2))
