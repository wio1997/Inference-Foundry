"""Loopback benchmark transport for PR 267's native 910C LLMEngine."""

from contextlib import nullcontext
from functools import partial
from itertools import count
import os
import signal
import threading

import torch
import torch.distributed as dist

from deepinfer.model_executor.parallel_utils.parallel_state import PG
from deepinfer.ascend_910c.diagnostics.progress import report_stage
from deepinfer.sampling_params import SamplingParams
from task18_deepinfer_http import CompletionService, RequestError, make_http_server


def trace_round(round_number: int, stage: str):
    return report_stage(f'first_request_round_{round_number:02d}_{stage}', interval=15, stack_after=30)


@torch.inference_mode()
def serve(engine, tokenizer, port: int, model_name: str) -> None:
    world = dist.new_group(backend='gloo')
    rank = dist.get_rank()
    dp = PG.cpu_data_parallel_group()
    shutdown = threading.Event()
    controller = CompletionService(
        tokenizer, model_name, vocab_size=engine.model.cfg.vocab_size,
        max_length=engine.config.max_model_len, max_pending=32,
        eos_token_ids=(engine.eos_token_id,),
    ) if rank == 0 else None
    assignments = count()
    requests = {}
    active = {}
    http = None
    server_thread = None
    handlers = {}
    if controller is not None:
        http = make_http_server(controller, '127.0.0.1', port, max_body_bytes=8 << 20, request_timeout=1200)
        server_thread = threading.Thread(target=http.serve_forever, daemon=True)
        server_thread.start()
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, lambda *_: shutdown.set())
        print(f'Native DeepInfer is ready on 127.0.0.1:{port}', flush=True)

    unfinished = False
    trace_request = os.environ.get('DEEPINFER_910C_TRACE_FIRST_REQUEST') == '1'
    remaining_traced_rounds = 0
    try:
        while True:
            message = [None]
            if controller is not None:
                arrivals, cancellations = [], []
                if not shutdown.is_set():
                    completion = controller.next_request(timeout=0 if unfinished else 0.025)
                    while completion is not None and len(arrivals) < 16:
                        index = next(assignments) % dp.size()
                        requests[completion.identifier] = (completion, index, [])
                        arrivals.append((index, completion.identifier, completion.token_ids,
                                         completion.max_tokens, completion.ignore_eos, completion.min_tokens))
                        if len(arrivals) < 16:
                            completion = controller.next_request(timeout=0)
                    for key, (ticket, index, _) in list(requests.items()):
                        if ticket.cancelled.is_set():
                            cancellations.append((index, key))
                            del requests[key]
                message[0] = (shutdown.is_set(), arrivals, cancellations)
            dist.broadcast_object_list(message, src=0, group=world)
            stop, arrivals, cancellations = message[0]
            if stop:
                break
            if trace_request and arrivals:
                remaining_traced_rounds = 32
                trace_request = False
            stage = nullcontext
            if remaining_traced_rounds:
                stage = partial(trace_round, 33 - remaining_traced_rounds)
                remaining_traced_rounds -= 1

            admission_errors = []
            if engine.is_driver:
                for index, key, ids, maximum, ignore_eos, minimum in arrivals:
                    if index != dp.rank():
                        continue
                    try:
                        params = SamplingParams(max_tokens=maximum, ignore_eos=ignore_eos,
                                                first_n_token_no_eos=minimum, temperature=0.0)
                        local_id = engine.add_request(ids, params)
                        active[local_id] = key
                    except Exception as error:
                        admission_errors.append((key, -1, None, str(error)))
                for index, key in cancellations:
                    if index != dp.rank():
                        continue
                    local_ids = [identifier for identifier, external in active.items() if external == key]
                    if local_ids:
                        engine.abort_request(local_ids)
                        for identifier in local_ids:
                            del active[identifier]

            had_work = unfinished or bool(arrivals) or bool(cancellations)
            with stage('global_unfinished'):
                unfinished = engine.has_unfinished_requests() if had_work else False
            with stage('engine_step' if unfinished else 'flush_inflight'):
                outputs = engine.step() if unfinished else engine.flush_inflight_reqs() if had_work else []
            if not engine.is_driver or not had_work:
                continue
            events = admission_errors
            for output in outputs:
                key = active.get(output.request_id)
                if key is None:
                    continue
                finish = (output.finish_reason or 'stop') if output.finished else None
                events.append((key, output.token_id, finish, None))
                if output.finished:
                    del active[output.request_id]
            results = [None] * dp.size() if controller is not None else None
            with stage('gather_outputs'):
                dist.gather_object(events, object_gather_list=results, dst=0, group=dp)
            if results is not None:
                for event_list in results:
                    for key, token, finish, error in event_list:
                        if key not in requests:
                            continue
                        ticket, _, tokens = requests[key]
                        if error is not None:
                            ticket.fail(RequestError(error, 500))
                        else:
                            if token >= 0:
                                tokens.append(token)
                            ticket.publish(tokens, finish)
                        if error is not None or finish is not None:
                            del requests[key]
    finally:
        if controller is not None:
            controller.close()
            for ticket, _, _ in requests.values():
                ticket.fail(RequestError('model service is stopping', 503))
            http.shutdown()
            http.server_close()
            server_thread.join()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
