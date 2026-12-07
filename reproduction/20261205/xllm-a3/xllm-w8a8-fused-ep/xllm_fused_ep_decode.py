"""Dispatch an ACLGraph bucket using the current replay's live-row vector."""

from functools import lru_cache

import torch

from xllm_fused_ep_layout import merge_routed_and_shared, prepare_dispatch


@lru_cache(maxsize=8)
def report_decode_routing(device, bucket_rows, dispatch_rows, capturing):
    print(f"TASK18_W8A8_FUSED_DECODE device={device} bucket_rows={bucket_rows} "
          f"dispatch_rows={dispatch_rows} capturing={int(capturing)}", flush=True)


def run_decode(moe, hidden, layout, live, group, native_dispatch=None, *, capturing=False):
    rows = prepare_dispatch(layout, hidden, None, live, moe._route_expert_rows)
    dispatch = torch.ops.task18_xllm_fused_ep.dispatch if native_dispatch is None else native_dispatch
    capacity = layout.dispatch_tokens * moe.cfg.ep_size * moe.topk
    result, _ = dispatch(
        rows.hidden, moe.experts_w13, moe.experts_w2, rows.ids,
        *moe._task18_fused_scales, rows.weights, rows.active, group, capacity, moe.cfg.swiglu_limit,
    )
    output = merge_routed_and_shared(moe, layout, rows, torch.where(rows.active.unsqueeze(1), result, 0))
    if native_dispatch is None:
        report_decode_routing(str(hidden.device), hidden.shape[0], layout.dispatch_tokens, capturing)
    return output
