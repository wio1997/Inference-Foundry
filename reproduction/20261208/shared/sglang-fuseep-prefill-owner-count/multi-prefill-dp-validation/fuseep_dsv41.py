"""1017/W8A8 mode2 physical400 candidate; consumes SGLang's trained routing."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
import hashlib
import os
from threading import Lock

import torch
from sglang.srt.runtime_context import get_exec, get_parallel

_G95_CAPTURE_DIR=os.environ.get('SGLANG_G95_ROUTE_CAPTURE_DIR','')
_USE_OWNER_COUNTS = os.environ.get("SGLANG_NPU_FUSEEP_OWNER_COUNTS") == "1"
if _USE_OWNER_COUNTS and _G95_CAPTURE_DIR and (Path(_G95_CAPTURE_DIR) / "ARMED").is_file():
    raise ValueError("Owner counts do not produce the per-expert diagnostic histogram")
if _G95_CAPTURE_DIR:
    import route_histogram_observer as _g94_observer
    print('G95_ROUTE_OBSERVER_LOADED pid=%d observer_sha256=%s' % (os.getpid(),hashlib.sha256(Path(_g94_observer.__file__).read_bytes()).hexdigest()),flush=True)

if os.environ.get('SGLANG_G95_MAPPING_AUDIT_PLAN'):
    print('G95_FUSEEP_LOADED pid=%d adapter_sha256=%s source=%s' % (os.getpid(), hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), __file__), flush=True)

_loaded = False
_group_names = {}
_PROVIDER_SHA256 = '5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea'


class PrefillRouteWorkspace:
    """Model-owned route metadata, ordered through dispatch completion."""

    def __init__(self):
        self.lock = Lock()
        self.buffers = None
        self.rows = 0
        self.geometry = None
        self.last_stream = None
        self.ready = None

    @contextmanager
    def use(self, device, rows, top_k, experts):
        with self.lock:
            stream = torch.npu.current_stream(device)
            changed_stream = self.last_stream is not None and stream != self.last_stream
            if changed_stream:
                if self.ready is None:
                    self.ready = torch.npu.Event()
                self.ready.record(self.last_stream)
                stream.wait_event(self.ready)
            geometry = (device, top_k, experts)
            if self.geometry != geometry or rows > self.rows:
                shape = (rows, top_k)
                self.buffers = (
                    torch.empty(shape, dtype=torch.int32, device=device),
                    torch.empty(shape, dtype=torch.float32, device=device),
                    torch.empty(shape, dtype=torch.bool, device=device),
                    torch.empty(rows, dtype=torch.bool, device=device),
                    torch.empty(experts, dtype=torch.int32, device=device),
                )
                self.rows = rows
                self.geometry = geometry
            if changed_stream:
                for buffer in self.buffers:
                    buffer.record_stream(stream)
            ids, probs, nonzero, active, counts = self.buffers
            try:
                yield ids[:rows], probs[:rows], nonzero[:rows], active[:rows], counts
            finally:
                self.last_stream = stream


def _load_binding():
    global _loaded
    if _loaded:
        return
    provider = Path(os.environ['SGLANG_DSV41_FUSED_MOE_OPAPI']).resolve()
    library = Path(os.environ['SGLANG_DSV41_FUSED_MOE_LIBRARY']).resolve()
    if hashlib.sha256(provider.read_bytes()).hexdigest() != _PROVIDER_SHA256:
        raise RuntimeError('Fused MoE provider differs from the pinned INT8 ABI')
    torch.ops.load_library(str(library))
    if Path(torch.ops.sglang_dsv41_fused.provider_path()).resolve() != provider:
        raise RuntimeError('Fused MoE resolved a different operator provider')
    _loaded = True


def received_capacity(global_limit, source_rows, topk, world_size, global_num_tokens):
    """Bound all incoming routes using SG's current DP-wide CPU metadata.

    DP counts cover full unsharded rows; each EP rank owns at most that DP's
    rows. max(DP rows)*EP*topk therefore remains safe for uneven DP lengths.
    Before a ForwardBatch exists, retain the original configured ceiling.
    """
    if global_limit <= 0 or source_rows < 0 or topk <= 0 or world_size != 16:
        raise ValueError('Invalid explicit capacity contract')
    if global_num_tokens is None:
        return global_limit
    if len(global_num_tokens) != 4 or any(not isinstance(n, int) or n < 0 for n in global_num_tokens):
        raise ValueError('Expected current four-DP CPU token counts')
    max_dp_rows = max(global_num_tokens)
    if max_dp_rows == 0:
        return global_limit
    if source_rows > max_dp_rows:
        raise ValueError(f'Source rows {source_rows} exceed DP metadata ceiling {max_dp_rows}')
    return min(global_limit, max_dp_rows * world_size * topk)


def exact_prefill_enabled(global_num_tokens, is_extend_in_batch, geometry):
    # The decision uses DP-global CPU metadata, never local source length.
    # Target/draft graphs use small global buckets and bypass this collective.
    return (geometry == (400, 6) and is_extend_in_batch
            and global_num_tokens is not None and max(global_num_tokens) > 128)


_histogram_groups = {}


def histogram_group(group):
    """A bounded scratch communicator for the 1600-byte physical-expert histogram."""
    import torch.distributed as dist
    import torch_npu
    key = id(group)
    if key not in _histogram_groups:
        ranks = dist.get_process_group_ranks(group)
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {"hccl_buffer_size": 16,
                               "group_name": "sglang_prefill_route_histogram"}
        small = dist.new_group(ranks=ranks, backend="hccl", pg_options=options)
        _histogram_groups[key] = small
    return _histogram_groups[key]



# One DP has four EP source ranks. Each source is bounded independently.
_PREFILL_SOURCE_ROWS = 2048
_DECODE_MAX_PADDED_ROWS = 128
_ROUTES_PER_ROW = 6


def prefill_receive_limit(dp_rows, is_extend):
    if (not is_extend or dp_rows is None or len(dp_rows) != 4
            or any(type(rows) is not int or rows < 0 for rows in dp_rows)
            or not any(rows > _DECODE_MAX_PADDED_ROWS for rows in dp_rows)):
        return None
    return 4 * _ROUTES_PER_ROW * sum(min(rows, _PREFILL_SOURCE_ROWS) for rows in dp_rows)
_batch_guard = ContextVar("fuseep_prefill_batch_guard", default=None)
_reported_batch_guard = False


class PrefillRouteCheck:
    def __init__(self, dp_rows, local_dp, device):
        self.dp_rows = tuple(dp_rows)
        self.local_dp = local_dp
        self.max_local_active_rows = min(self.dp_rows[local_dp], _PREFILL_SOURCE_ROWS)
        self.receive_limit = prefill_receive_limit(self.dp_rows, True)
        self.errors = torch.zeros(2, dtype=torch.int32, device=device)
        self.layers = 0

    def safe_inputs(self, ids, probs, active, total_experts):
        self.layers += 1
        if len(active) > self.max_local_active_rows:
            # The eager DP pad appends padding. Keep the tensor's physical
            # shape and count any positive routes beyond its local row budget.
            tail = active[self.max_local_active_rows:]
            self.errors[1].add_(tail.sum(dtype=torch.int32))
            tail.zero_()
            ids[self.max_local_active_rows:].zero_()
        if ids.numel():
            invalid = (ids < 0) | (ids >= total_experts)
            self.errors[0].add_((invalid & active[:, None]).sum(dtype=torch.int32))
            ids.masked_fill_(invalid, 0)
            return probs.masked_fill(invalid, 0)
        return probs

    def check(self, group, dist):
        dist.all_reduce(self.errors, op=dist.ReduceOp.SUM, group=histogram_group(group))
        invalid, unexpected = self.errors.tolist()
        if invalid or unexpected:
            raise ValueError(
                f"FuseEP Prefill batch has {invalid} invalid active expert routes "
                f"and {unexpected} active rows beyond their padded DP source limits"
            )


@contextmanager
def prefill_route_guard_scope(forward_batch, device):
    global _reported_batch_guard
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph

    parallel = get_parallel()
    dp_rows = get_dp_global_num_tokens()
    batch_dp_rows = forward_batch.global_num_tokens_padded_cpu
    if batch_dp_rows is None:
        batch_dp_rows = forward_batch.global_num_tokens_cpu
    eligible = (prefill_receive_limit(dp_rows, get_is_extend_in_batch()) is not None
                and tuple(batch_dp_rows or ()) == tuple(dp_rows)
                and forward_batch.tbo_children is None
                and parallel.attn_dp_size == parallel.attn_tp_size == 4
                and not get_is_capture_mode() and not is_in_breakable_cuda_graph())
    if not eligible:
        yield
        return

    import logging
    import torch.distributed as dist

    group = parallel.moe_ep_group.device_group
    if group.size() != 16:
        yield
        return
    state = PrefillRouteCheck(dp_rows, parallel.attn_dp_rank, device)
    token = _batch_guard.set(state)
    try:
        yield
        # The layer stack has exited. Guard outputs before any caller can use them.
        state.check(group, dist)
        if state.layers and not _reported_batch_guard:
            logging.getLogger(__name__).info(
                "FuseEP batch route guard rank=%s layers=%s dp_rows=%s local_dp=%s",
                dist.get_rank(), state.layers, state.dp_rows, state.local_dp,
            )
            _reported_batch_guard = True
    finally:
        _batch_guard.reset(token)


def _exact_owner_capacity(ids, active, group, global_limit, dist):
    """All-reduce exact owner totals with one extra bin for invalid IDs."""
    from fuseep_owner_counts import owner_counts

    # Keep one collective shape on all EP ranks even for empty source batches.
    counts = owner_counts(ids.contiguous(), active.contiguous())
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=histogram_group(group))
    invalid = counts[-1]
    maximum = counts[:-1].max()
    # Transfer one scalar, just like the 400-bin path.
    received = int(torch.where(invalid > 0, -invalid, maximum).item())
    if received < 0:
        raise ValueError(f"Encountered {-received} invalid active expert routes")
    capacity = max(1, received)
    if capacity > global_limit:
        raise ValueError(f"Actual incoming routes {capacity} exceed configured ceiling {global_limit}")
    return capacity


def exact_received_capacity(ids, active, group, total_experts, global_limit, layer_id=None, global_tokens=None):
    """Count all active expert routes; return the largest exact owner total.

    One tiny EP histogram reduction plus one CPU scalar read is intentional
    for eager large-prefill only. No route/token truncation or approximation.
    """
    import torch.distributed as dist
    if total_experts % group.size() or ids.ndim != 2 or active.shape != ids.shape[:1]:
        raise ValueError('Invalid expert owner/count geometry')
    if _USE_OWNER_COUNTS and total_experts == 400 and group.size() == 16:
        return _exact_owner_capacity(ids, active, group, global_limit, dist)
    hist = torch.zeros(total_experts, dtype=torch.int32, device=ids.device)
    votes = active.unsqueeze(-1).expand_as(ids).reshape(-1).to(torch.int32)
    hist.scatter_add_(0, ids.reshape(-1).long(), votes)
    dist.all_reduce(hist, op=dist.ReduceOp.SUM, group=histogram_group(group))
    incoming = hist.reshape(group.size(), -1).sum(dim=1)
    capacity = max(1, int(incoming.max().item()))
    if capacity > global_limit:
        raise ValueError(f'Actual incoming routes {capacity} exceed configured ceiling {global_limit}')
    if _G95_CAPTURE_DIR:
        _g94_observer.observe(hist,capacity,layer_id,global_tokens,group)
    return capacity


def forward_fuseep_dsv41(layer, hidden_states, topk_output):
    """Return unscaled routed output at the existing FuseEP boundary.

    SGLang retains shared-expert execution, output scaling and model merge.
    Existing mode2 checkpoint postprocessing owns NZ weights and INT64 scales.
    """
    if layer.moe_runner_config.swiglu_limit != 10.0:
        raise ValueError('This isolated candidate requires the 1017 raw clamp10')
    if get_exec().moe.fuseep_mode != 2:
        raise ValueError("The 1017 candidate requires FuseEP mode2")
    routing_contract = (layer.num_experts, layer.top_k)
    if (hidden_states.shape[0] > 2048
            or routing_contract not in {(400, 6), (128, 3)}
            or topk_output.topk_ids.shape[-1] != layer.top_k):
        raise ValueError(
            f"Unexpected 1017 target/draft routing: E/K={routing_contract}, "
            f"rows={hidden_states.shape[0]}, observedK={topk_output.topk_ids.shape[-1]}")
    routed_mega_moe = getattr(layer, "task18_routed_mega_moe", None)
    if routed_mega_moe is not None:
        dispatch_rows = routed_mega_moe.batch_dispatch_rows()
        if dispatch_rows:
            return routed_mega_moe(hidden_states, topk_output, dispatch_rows=dispatch_rows)
    _load_binding()
    group = get_parallel().moe_ep_group.device_group
    group_key = (id(group), hidden_states.device.index)
    if group_key not in _group_names:
        backend = group._get_backend(torch.device('npu'))
        _group_names[group_key] = backend.get_hccl_comm_name(group.rank())
    capacity = int(os.environ['SGLANG_DSV41_FUSED_MOE_MAX_RECV_TOKENS'])
    configured_capacity = capacity
    if capacity <= 0:
        raise ValueError('An explicit positive received-row capacity is required')
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch
    global_tokens = get_dp_global_num_tokens()
    capacity = received_capacity(capacity, hidden_states.shape[0], layer.top_k,
                                 group.size(), global_tokens)
    exact = (global_tokens is not None and max(global_tokens) > 128
             and exact_prefill_enabled(global_tokens, get_is_extend_in_batch(), routing_contract))
    workspace = getattr(layer, 'fuseep_prefill_route_workspace', None)
    scratch = nullcontext(None)
    local_experts = layer.w13_weight.shape[0]
    if workspace is not None and exact:
        from sglang.srt.model_executor.runner import get_is_capture_mode
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph

        if not get_is_capture_mode() and not is_in_breakable_cuda_graph():
            scratch = workspace.use(hidden_states.device, hidden_states.shape[0], layer.top_k, local_experts)
    with scratch as reused:
        # Standard NPU top-k represents padded rows by zero routing weights.
        if reused is None:
            ids = topk_output.topk_ids.to(torch.int32)
            probs = topk_output.topk_weights.to(torch.float32)
            active = probs.ne(0).any(dim=-1)
            ids = torch.where(active.unsqueeze(-1), ids, 0)
            counts = None
        else:
            ids, probs, nonzero, active, counts = reused
            ids.copy_(topk_output.topk_ids)
            probs.copy_(topk_output.topk_weights)
            torch.ne(probs, 0, out=nonzero)
            torch.any(nonzero, dim=-1, out=active)
            ids.masked_fill_(~active.unsqueeze(-1), 0)
        state = _batch_guard.get() if exact else None
        if (state is not None and tuple(global_tokens) == state.dp_rows
                and configured_capacity >= state.receive_limit):
            capacity = state.receive_limit
            probs = state.safe_inputs(ids, probs, active, layer.num_experts)
        elif exact:
            capacity = exact_received_capacity(ids, active, group, layer.num_experts, capacity,
                                               layer_id=layer.layer_id, global_tokens=global_tokens)
        out = torch.zeros_like(hidden_states)
        if counts is None:
            counts = torch.empty((local_experts,), dtype=torch.int32, device=hidden_states.device)
        torch.ops.sglang_dsv41_fused.dispatch(
            hidden_states, [layer.w13_weight], [layer.w2_weight], ids,
            [layer.w13_weight_scale], [layer.w2_weight_scale], probs,
            _group_names[group_key], capacity, 10.0, group.size(), active,
            out, counts,
        )
    return out
