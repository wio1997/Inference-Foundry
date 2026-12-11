"""Render a DSpark Decode readback candidate against the pinned Ascend sources."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path


WORKER_SHA = "2e4c80195e0a779610711db005255c0732b8e166d77b85185a04d07138f6db71"
SCHEDULER_SHA = "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990"


def patch_method(text, name, changes):
    method, = (item for item in ast.walk(ast.parse(text))
               if isinstance(item, ast.FunctionDef) and item.name == name)
    lines = text.splitlines(keepends=True)
    begin, end = method.lineno - 1, method.end_lineno
    block = "".join(lines[begin:end])
    for anchor, replacement in changes:
        if block.count(anchor) != 1:
            raise ValueError(f"Unexpected {name} anchor: {anchor!r}")
        block = block.replace(anchor, replacement, 1)
    return "".join(lines[:begin]) + block + "".join(lines[end:])


def render_worker(source):
    if sha256(source).hexdigest() != WORKER_SHA:
        raise ValueError("Unexpected DSpark worker source")
    signature = "        pp_proxy_tensors: Optional[PPProxyTensors] = None,\n"
    dispatch = "        return self._forward_decode(batch, on_publish, grammar_barrier)\n"
    worker = patch_method(source.decode(), "forward_batch_generation", [
        (signature, signature + "        on_accepted_output=None,\n"),
        (dispatch, "        return self._forward_decode(\n"
                   "            batch, on_publish, grammar_barrier, on_accepted_output=on_accepted_output\n"
                   "        )\n"),
    ])
    commit = "        self._commit_target_mamba_states_after_verify(\n"
    prepare = '''        def accepted_output_fields():
            return (
                accept.out_tokens.reshape(-1),
                accept.commit_lens,
                self._block_accept_lens(accept=accept, folded_accept=graph_accept, bs=bs),
                layout.verify_lens.to(torch.int32) if layout is not None else None,
            )

        fields = None
        early_readback = None
        if (
            on_accepted_output is not None
            and sampling_mask_capture is None
            and logits_output.auxiliary_device_output is None
        ):
            fields = accepted_output_fields()
            early_readback = on_accepted_output(fields)

'''
    old_result = '''        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.out_tokens.reshape(-1),
            accept_lens=accept.commit_lens,
            block_accept_lens=self._block_accept_lens(
                accept=accept, folded_accept=graph_accept, bs=bs
            ),
            cap_lens=(
                layout.verify_lens.to(torch.int32) if layout is not None else None
            ),
'''
    new_result = '''        if fields is None:
            fields = accepted_output_fields()
        token_ids, accept_lens, block_accept_lens, cap_lens = fields
        result = GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=token_ids,
            accept_lens=accept_lens,
            block_accept_lens=block_accept_lens,
            cap_lens=cap_lens,
'''
    tail = "            new_seq_lens=accept.new_seq_lens,\n        )\n"
    tail_anchor = ("            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),\n" + tail)
    return patch_method(worker, "_forward_decode", [
        ("        coordination_plan=None,\n", "        coordination_plan=None,\n        on_accepted_output=None,\n"),
        (commit, prepare + commit),
        (old_result, new_result),
        (tail_anchor, tail_anchor + "        if early_readback is not None:\n"
         "            result._task18_decode_readback = early_readback\n        return result\n"),
    ])


SUBMIT = '''    def _task18_submit_decode_readback(self, fields):
        from sglang.srt.utils.device import async_d2h

        self.copy_stream.wait_stream(self.forward_stream)
        with self.copy_stream_ctx:
            host = tuple(async_d2h(tensor) if tensor is not None else None for tensor in fields)
            event = self.device_module.Event()
            event.record()
        self._task18_decode_readback_lease = event
        return event, host

    @staticmethod
    def _task18_decode_output_names():
        return ("next_token_ids", "accept_lens", "block_accept_lens", "cap_lens")

'''


def render_scheduler(source):
    if sha256(source).hexdigest() != SCHEDULER_SHA:
        raise ValueError("Unexpected scheduler source")
    text = source.decode()
    opt = "        self.enable_skip_finishing_decode = True\n"
    launch = "            # Launch the current batch\n"
    text = patch_method(text, "event_loop_overlap", [(opt, opt
        + '        self._task18_decode_readback_mode = os.environ.get("SGLANG_TASK18_DECODE_READBACK")\n'
        + "        self._task18_decode_readback_lease = None\n"
        + "        self._task18_decode_readback_steps = 0\n"),
        (launch, '''            if (
                self._task18_decode_readback_mode == "shadow" and batch is not None
                and batch.is_extend_in_batch and not process_last_batch_early and self.result_queue
            ):
                previous, result = self.result_queue[0]
                early = getattr(result, "_task18_decode_readback", None)
                native = getattr(result, "copy_done", None)
                if early is not None and native is not None and previous.forward_mode.is_decode():
                    early_ready = early[0].query()
                    native_ready = native.query()
                    logger.info("TASK18_SHADOW_READINESS tp=%s prior=%s early=%d native=%d epoch_ns=%s",
                                get_parallel().tp_rank, previous.forward_iter,
                                early_ready is True, native_ready is True, time.time_ns())
''' + launch)])
    forward = "                    self.forward_stream.wait_stream(self.schedule_stream)\n"
    after_wait = "                    if gpu_only_lens:\n"
    dispatch = "                        # FIXME: pp is not compatible with overlap\n"
    text = patch_method(text, "run_batch", [
        (forward + after_wait, forward + '''                    lease = getattr(self, "_task18_decode_readback_lease", None)
                    if lease is not None:
                        # The next graph replay can overwrite the accepted-output slots.
                        self.forward_stream.wait_event(lease)
                        self._task18_decode_readback_lease = None
''' + after_wait),
        (dispatch, '''                        if (
                            _is_npu and get_parallel().pp_size == 1
                            and getattr(self, "_task18_decode_readback_mode", None) in ("shadow", "early")
                            and batch.spec_algorithm.is_dspark()
                            and batch.forward_mode.is_decode() and not batch.is_extend_in_batch
                            and not batch.return_logprob and not batch.return_hidden_states
                            and not self.enable_async_d2h_copy
                        ):
                            fwd_kwargs["on_accepted_output"] = self._task18_submit_decode_readback
''' + dispatch),
    ])
    copy_fn = "        copy_fn = partial(\n"
    text = patch_method(text, "_copy_result_to_cpu", [(copy_fn, '''        early = getattr(batch_result, "_task18_decode_readback", None)
        if early is not None and self._task18_decode_readback_mode == "early":
            auxiliary = (
                batch_result.logits_output.auxiliary_device_output,
                batch_result.logits_output.sampling_mask_output,
                batch_result.forward_auxiliary_output,
                batch_result.routed_experts_output,
                batch_result.indexer_topk_output,
                batch_result.kv_weight_version_record,
                batch_result.expert_distribution_metrics,
            )
            if all(value is None for value in auxiliary):
                batch_result.copy_done, host = early
                for name, tensor in zip(self._task18_decode_output_names(), host, strict=True):
                    setattr(batch_result, name, tensor)
                self._task18_decode_readback_steps += 1
                if self._task18_decode_readback_steps % 64 == 1:
                    logger.info("TASK18_EARLY_DECODE_READBACK tp=%s step=%s epoch_ns=%s",
                                get_parallel().tp_rank, batch.forward_iter, time.time_ns())
                return
''' + copy_fn)])
    decode = "            self.batch_result_processor.process_batch_result_decode(batch, result)\n"
    text = patch_method(text, "process_batch_result", [(decode, '''            early = getattr(result, "_task18_decode_readback", None)
            if early is not None and self._task18_decode_readback_mode == "shadow":
                # The normal copy was recorded later on the same stream.
                result.copy_done.synchronize()
                for name, value in zip(self._task18_decode_output_names(), early[1], strict=True):
                    expected = getattr(result, name)
                    if value is None or expected is None:
                        matches = value is expected
                    else:
                        matches = (value.dtype == expected.dtype and value.shape == expected.shape
                                   and torch.equal(value, expected))
                    if not matches:
                        raise RuntimeError(f"Early DSpark output differs from the native copy: {name}")
                self._task18_decode_readback_steps += 1
                if self._task18_decode_readback_steps % 64 == 1:
                    logger.info("TASK18_SHADOW_DECODE_READBACK tp=%s step=%s epoch_ns=%s",
                                get_parallel().tp_rank, batch.forward_iter, time.time_ns())
''' + decode)])
    anchor = "    def _copy_result_to_cpu(\n"
    assert text.count(anchor) == 1
    return text.replace(anchor, SUBMIT + anchor, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheduler", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rendered = {"scheduler.py": render_scheduler(args.scheduler.read_bytes()),
                "dspark_worker_v2.py": render_worker(args.worker.read_bytes())}
    for name, text in rendered.items():
        compile(text, name, "exec")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, text in rendered.items():
        (args.output / name).write_text(text)
    print(json.dumps({name: sha256(text.encode()).hexdigest() for name, text in rendered.items()}, indent=2))
