"""Keep routed MegaMoE and skip padded shared-expert work in skewed eager batches."""

import argparse
from hashlib import sha256
from pathlib import Path


SOURCE_SHA256 = "53956c76c5e93b0f74e8bd227469a7a06196a8d0e0ff06e44d1623106125368f"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected MegaMoE source anchor: {old.strip()}")
    return source.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("destination", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--overlap", action="store_true")
    variant.add_argument("--reuse-dispatch", action="store_true")
    args = parser.parse_args()
    raw = args.original.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The input is not the pinned W8A8 MegaMoE model source")
    start = raw.index(b"class DeepseekV41MegaMoE(")
    end = raw.index(b"class DeepseekV41DecoderLayer(", start)
    moe = raw[start:end].decode()
    moe = replace_once(moe, '        rows = min(layout.dispatch_tokens, self.max_tokens_per_rank)\n', '''        rows = min(layout.dispatch_tokens, self.max_tokens_per_rank)
        # All EP ranks use the same dispatch shape and shared mode. Only
        # the local shared FFN shrinks to this sender's valid token prefix.
        raw_counts = () if graph else metadata.raw_dp_execution_token_counts
        separate_shared = (
            not graph
            and bool(self._shared_args)
            and not self.w4a8_dynamic
            and cfg.dp_size > 1
            and layout.dispatch_tokens >= 512
            and 4 * sum(raw_counts) <= 3 * layout.dispatch_tokens * cfg.tp_size * cfg.dp_size
        )
        shared_args = {} if separate_shared else self._shared_args
''')
    moe = replace_once(moe, '                **self._shared_args,\n', '                **shared_args,\n')
    moe = replace_once(moe, '''        if not self._shared_args:
            result = result + self._shared_output(local)
''', '''        if separate_shared:
            active_rows = raw_counts[cfg.dp_rank]
            valid_rows = min(layout.valid_tokens, max(0, active_rows - cfg.tp_rank * layout.shard_tokens))
            if valid_rows:
                result[:valid_rows].add_(self._shared_output(local[:valid_rows]))
            if not self._task18_shared_reported:
                self._task18_shared_reported = True
                print(f"TASK18_PREFILL_SHARED_EXPERT dispatch={layout.dispatch_tokens} valid={valid_rows}", flush=True)
        elif not self._shared_args:
            result = result + self._shared_output(local)
''')
    moe = replace_once(moe, '        self.ccl_buffer_size = cfg.mega_moe_ccl_buffer_size\n',
                       '        self.ccl_buffer_size = cfg.mega_moe_ccl_buffer_size\n'
                       '        self._task18_shared_reported = layer_id != 0\n')
    result = raw[:start] + moe.encode() + raw[end:]
    if args.overlap:
        result = overlap_shared_expert(result.decode()).encode()
    if args.reuse_dispatch:
        result = reuse_eager_dispatch(result.decode()).encode()
    compile(result, str(args.destination), "exec")
    with args.destination.open("xb") as stream:
        stream.write(result)


def overlap_shared_expert(source):
    source = replace_once(source, "TokenParallelLayout, dp_gather_tokens\n",
                          "TokenParallelLayout, dp_gather_tokens, shared_expert_stream\n")
    source = replace_once(source, '        shared_args = {} if separate_shared else self._shared_args\n', '''        shared_args = {} if separate_shared else self._shared_args
        valid_rows = 0
        auxiliary = None
        if separate_shared:
            active_rows = raw_counts[cfg.dp_rank]
            valid_rows = min(layout.valid_tokens, max(0, active_rows - cfg.tp_rank * layout.shard_tokens))
            if valid_rows:
                current = torch.npu.current_stream(local.device)
                auxiliary = shared_expert_stream(local.device)
                auxiliary.wait_stream(current)
                local.record_stream(auxiliary)
                with torch.npu.stream(auxiliary):
                    shared = self._shared_output(local[:valid_rows])
''')
    source = replace_once(source, '''            active_rows = raw_counts[cfg.dp_rank]
            valid_rows = min(layout.valid_tokens, max(0, active_rows - cfg.tp_rank * layout.shard_tokens))
            if valid_rows:
                result[:valid_rows].add_(self._shared_output(local[:valid_rows]))
''', '''            if auxiliary is not None:
                current.wait_stream(auxiliary)
                shared.record_stream(current)
                result[:valid_rows].add_(shared)
''')
    return replace_once(source, 'TASK18_PREFILL_SHARED_EXPERT dispatch=',
                        'TASK18_PREFILL_SHARED_EXPERT overlap=1 dispatch=')


def reuse_eager_dispatch(source):
    source = replace_once(source, "        self._task18_shared_reported = layer_id != 0\n",
                          "        self._task18_shared_reported = layer_id != 0\n"
                          "        self._task18_reuse_reported = layer_id != 1\n")
    start = source.index('class DeepseekV41MegaMoE(')
    end = source.index('class DeepseekV41DecoderLayer(', start)
    moe = source[start:end]
    anchor = "    def forward(\n"
    moe = replace_once(moe, anchor, '''    def _reuse_eager_dispatch(self, ctx, layout, inputs):
        x = inputs[0]
        stream = torch.npu.current_stream(x.device)
        key = ("v41_prefill_padded_dispatch", x.device, stream.npu_stream, layout.dispatch_tokens,
               tuple((tensor.shape, tensor.dtype) for tensor in inputs))
        if key not in ctx.layer_shared_cache:
            buffers = tuple(layout.pad_dispatch(tensor) for tensor in inputs)
            ctx.layer_shared_cache[key] = buffers
            return buffers
        buffers = ctx.layer_shared_cache[key]
        # MegaMoE consumes these tensors as inputs on this same stream.
        # Once created, the masked tail remains zero for the whole forward.
        for buffer, tensor in zip(buffers, inputs, strict=True):
            buffer[:tensor.shape[0]].copy_(tensor)
        if not self._task18_reuse_reported:
            self._task18_reuse_reported = True
            print(f"TASK18_PREFILL_DISPATCH_REUSE dispatch={layout.dispatch_tokens} local={layout.shard_tokens}", flush=True)
        return buffers

''' + anchor)
    moe = replace_once(moe, "        routed = [\n", '''        if separate_shared and layout.dispatch_tokens > layout.shard_tokens:
            dispatch, dispatch_ids, dispatch_weights = self._reuse_eager_dispatch(
                ctx, layout, (local, indices.to(torch.int32), weights.float()),
            )
        else:
            dispatch = layout.pad_dispatch(local)
            dispatch_ids = layout.pad_dispatch(indices.to(torch.int32))
            dispatch_weights = layout.pad_dispatch(weights.float())
        routed = [
''')
    moe = replace_once(moe, '''                layout.pad_dispatch(local).split(rows),
                layout.pad_dispatch(indices.to(torch.int32)).split(rows),
                layout.pad_dispatch(weights.float()).split(rows),
''', '''                dispatch.split(rows),
                dispatch_ids.split(rows),
                dispatch_weights.split(rows),
''')
    return source[:start] + moe + source[end:]


if __name__ == "__main__":
    main()
