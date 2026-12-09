"""Compare full-row exact FuseEP with two EP waves of 1024 rows each."""

import argparse
from hashlib import sha256
from pathlib import Path


def replace(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f"Unexpected multi-Prefill probe source at {old[:60]}")
    return text.replace(old,new,1)


def prepare(s):
    s=replace(s,"DP_CASES = ((8192, 8192, 0, 0), (8192, 8192, 8192, 8192))",
              "DP_CASES = ((8192, 8192, 8192, 8192),)\nWAVE_ROWS = 1024")
    s=replace(s,'''    def invoke(route_ids, route_probs, mask, capacity):
        torch.ops.sglang_dsv41_fused.dispatch(
            x, w1, w2, route_ids, s1, s2, route_probs, comm, capacity, 10.0, EP, mask, out, counts,
        )
''','''    wave_counts = torch.empty_like(counts)
    # There are 16 full sender ranks. Sum every top-k slot conservatively.
    wave_limit = EP * WAVE_ROWS * TOPK

    def invoke(inputs, route_ids, route_probs, mask, capacity, output, found):
        torch.ops.sglang_dsv41_fused.dispatch(
            inputs, w1, w2, route_ids, s1, s2, route_probs, comm, capacity, 10.0, EP, mask, output, found,
        )
''')
    s=replace(s,'''            if state is None:
                cap = module._exact_owner_capacity(current_ids, current_mask, group, limit, dist)
                route_probs = probs
            else:
                route_probs = state.safe_inputs(current_ids, probs, current_mask, EXPERTS)
                cap = state.receive_limit
            invoke(current_ids, route_probs, current_mask, cap)
''','''            if state is None:
                cap = module._exact_owner_capacity(current_ids, current_mask, group, limit, dist)
                invoke(x, current_ids, probs, current_mask, cap, out, counts)
            else:
                route_probs = state.safe_inputs(current_ids, probs, current_mask, EXPERTS)
                counts.zero_()
                for offset in (0, WAVE_ROWS):
                    part = slice(offset, offset + WAVE_ROWS)
                    invoke(x[part], current_ids[part], route_probs[part], current_mask[part],
                           wave_limit, out[part], wave_counts)
                    counts.add_(wave_counts)
''')
    s=replace(s,'''        "local_rows": len(ids_cpu), "local_active_rows": int(active_cpu.sum()), "recv_limit": limit,''',
                '''        "local_rows": len(ids_cpu), "local_active_rows": int(active_cpu.sum()),
        "control_limit": limit, "wave_limit": wave_limit, "waves": 2,''')
    return s


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    raw=a.original.read_bytes()
    if sha256(raw).hexdigest()!="5f60e763c9278d85c5264c75719b8cee3de509efd61ec499898900c981cf9737":
        raise ValueError("Unexpected measured source")
    result=prepare(raw.decode())
    compile(result,str(a.output),"exec")
    a.output.write_text(result)
