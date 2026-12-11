"""Use the measured 3072-row EP16 kernel with a two-wave receive fallback."""

from stage_compact_prefill import once


WIDE_DISPATCH = '''_WIDE_UNSPLIT_OWNER_LIMIT = 32768
_wide_reported = set()


def _wide_prefill_mode(routing, parallel, dp_rows, extending):
    if (os.environ.get('SGLANG_TASK18_WIDE_PREFILL_48K') != '1'
            or routing != (400, 6) or not extending or _in_replay_tail_rows.get()
            or dp_rows is None or len(dp_rows) != 4 or max(dp_rows) != 12288
            or parallel.attn_tp_size != 4 or parallel.attn_dp_size != 4
            or parallel.moe_ep_size != 16):
        return False
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph

    return not get_is_capture_mode() and not is_in_breakable_cuda_graph()


def _wide_dispatch_shape(received, configured_limit, unsplit_limit):
    total, first, second, invalid = received
    if invalid:
        raise ValueError(f'Encountered {invalid} invalid active wide Prefill routes')
    if total <= min(configured_limit, unsplit_limit):
        return (max(1, total),)
    if max(first, second) > configured_limit:
        raise ValueError('Wide Prefill exact receive capacity exceeds configured wave limit')
    return (max(1, first), max(1, second))


def _run_wide_prefill(layer, x, ids, probs, active, group, name, configured_limit):
    import torch.distributed as dist
    from fuseep_owner_counts import owner_counts

    cut = 2048
    if group.size() != 16 or x.shape[0] > 3072:
        raise ValueError('Wide Prefill requires EP16 and no more than 3072 local rows')
    slices = (slice(0, cut), slice(cut, None))
    local = [
        owner_counts(ids[part].contiguous(), active[part].contiguous())
        if active[part].numel() else torch.zeros(17, dtype=torch.int32, device=x.device)
        for part in slices
    ]
    counts = torch.stack(local)
    # One small reduction fixes both wave capacities and the same EP-wide
    # path decision for all ranks before either large dispatch starts.
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=histogram_group(group))
    first, second = counts.cpu().tolist()
    total = max(a + b for a, b in zip(first[:-1], second[:-1]))
    received = (total, max(first[:-1]), max(second[:-1]), first[-1] + second[-1])
    capacities = _wide_dispatch_shape(received, configured_limit, _WIDE_UNSPLIT_OWNER_LIMIT)
    mode = 'whole' if len(capacities) == 1 else 'split'
    out = torch.zeros_like(x)
    matched = torch.empty((25,), dtype=torch.int32, device=x.device)
    for part, capacity in zip((slice(None),) if mode == 'whole' else slices, capacities):
        values, idx, weight, mask, dest = x[part], ids[part], probs[part], active[part], out[part]
        if not values.shape[0]:
            # Inactive peers still issue the same collective with an
            # explicitly masked row; their original output remains empty.
            values = x.new_zeros((1, x.shape[1]))
            idx = ids.new_zeros((1, 6))
            weight = probs.new_zeros((1, 6))
            mask = active.new_zeros((1,))
            dest = torch.zeros_like(values)
        torch.ops.sglang_dsv41_fused.dispatch(
            values, [layer.w13_weight], [layer.w2_weight], idx,
            [layer.w13_weight_scale], [layer.w2_weight_scale], weight,
            name, capacity, 10.0, group.size(), mask, dest, matched,
        )
    # Emit each newly observed rank/layer/dispatch family to avoid per-step logging.
    key = (dist.get_rank(), layer.layer_id, mode, x.shape[0])
    if key not in _wide_reported:
        _wide_reported.add(key)
        import logging
        logging.getLogger(__name__).info(
            'TASK18_WIDE48_FUSEEP rank=%d layer=%d mode=%s rows=%d max_receive=%d',
            key[0], key[1], key[2], key[3], received[0],
        )
    return out


'''


def expert_code(source):
    entry = "def forward_fuseep_dsv41(layer, hidden_states, topk_output):\n"
    source = once(source, entry, WIDE_DISPATCH + entry)
    gate = """    routing_contract = (layer.num_experts, layer.top_k)
    if (hidden_states.shape[0] > 2048
"""
    source = once(source, gate, """    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch

    parallel = get_parallel()
    routing_contract = (layer.num_experts, layer.top_k)
    wide = False
    if os.environ.get('SGLANG_TASK18_WIDE_PREFILL_48K') == '1' and not _in_replay_tail_rows.get():
        wide = _wide_prefill_mode(
            routing_contract, parallel, get_dp_global_num_tokens(), get_is_extend_in_batch()
        )
    if (hidden_states.shape[0] > (3072 if wide else 2048)
""")
    source = once(source, "    if routed_mega_moe is not None:\n",
                  "    if routed_mega_moe is not None and not wide:\n")
    owner = "    group = get_parallel().moe_ep_group.device_group\n"
    source = once(source, owner, "    group = parallel.moe_ep_group.device_group\n")
    capacity = """    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch
    global_tokens = get_dp_global_num_tokens()
    capacity = received_capacity(capacity, hidden_states.shape[0], layer.top_k,
                                 group.size(), global_tokens)
    exact = (global_tokens is not None and max(global_tokens) > 128
             and exact_prefill_enabled(global_tokens, get_is_extend_in_batch(), routing_contract))
"""
    source = once(source, capacity, """    if wide:
        ids = topk_output.topk_ids.to(torch.int32)
        probs = topk_output.topk_weights.to(torch.float32)
        active = probs.ne(0).any(dim=-1)
        ids = torch.where(active.unsqueeze(-1), ids, 0)
        return _run_wide_prefill(
            layer, hidden_states, ids, probs, active, group, _group_names[group_key], capacity
        )
    global_tokens = get_dp_global_num_tokens()
    capacity = received_capacity(capacity, hidden_states.shape[0], layer.top_k,
                                 group.size(), global_tokens)
    exact = (global_tokens is not None and max(global_tokens) > 128
             and exact_prefill_enabled(global_tokens, get_is_extend_in_batch(), routing_contract))
""")
    return source
