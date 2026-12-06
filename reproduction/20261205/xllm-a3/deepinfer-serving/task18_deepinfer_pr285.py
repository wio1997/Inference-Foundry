"""Serve benchmark completions through PR 285's shared DeepInfer engine."""

import argparse
import json
import signal
import threading
import time
from functools import partial
from itertools import count
from pathlib import Path

from task18_deepinfer_http import CompletionService, RequestError, make_http_server


def drive(llm, dist, group, sampling_params, service, stopping):
    """Assign work to DP drivers and let the native engine coordinate CP."""
    rank = dist.get_rank(group)
    size = dist.get_world_size(group)
    source = dist.get_global_rank(group, 0)
    sequence = count()
    tickets = {}
    active = {}
    routing = [0] * size
    coordination = {"admission_seconds": 0.0, "output_gather_seconds": 0.0}
    first_request = None

    def admit():
        nonlocal first_request
        commands = None
        if service is not None:
            commands = [([], []) for _ in range(size)]
            for key, (ticket, owner, _) in list(tickets.items()):
                if stopping.is_set() or ticket.cancelled.is_set():
                    if stopping.is_set():
                        ticket.fail(RequestError("model service is stopping", 503))
                    commands[owner][1].append(key)
                    del tickets[key]
            for _ in range(16):
                if stopping.is_set():
                    break
                ticket, first_request = first_request, None
                if ticket is None:
                    ticket = service.next_request(timeout=0)
                if ticket is None:
                    break
                if ticket.cancelled.is_set():
                    continue
                owner = next(sequence) % size
                routing[owner] += 1
                tickets[ticket.identifier] = (ticket, owner, [])
                commands[owner][0].append((ticket.identifier, ticket.token_ids, ticket.max_tokens,
                                            ticket.ignore_eos, ticket.min_tokens))

        local = [None]
        start = time.monotonic()
        dist.scatter_object_list(local, commands, src=source, group=group)
        coordination["admission_seconds"] += time.monotonic() - start
        arrivals, cancellations = local[0]
        errors = []
        for key, ids, maximum, ignore_eos, minimum in arrivals:
            try:
                options = sampling_params(temperature=0, max_tokens=maximum, ignore_eos=ignore_eos,
                                          first_n_token_no_eos=minimum)
                request = llm._add_request(None, options, prompt_token_ids=ids)
                active[request.request_id] = key
            except Exception as error:
                errors.append((key, -1, None, str(error)))
        for key in cancellations:
            ids = [request_id for request_id, external_id in active.items() if external_id == key]
            if ids:
                llm.llm_engine.abort_request(ids)
                for request_id in ids:
                    del active[request_id]
        admission_errors[:] = errors

    def publish(outputs):
        events = list(admission_errors)
        for output in outputs:
            key = active.get(output.request_id)
            if key is None:
                continue
            finish = None
            error = None
            if output.finished:
                finish = output.finish_reason
                if finish not in ("stop", "length"):
                    error = f"DeepInfer request failed: {finish}"
                del active[output.request_id]
            events.append((key, output.token_id, finish, error))

        results = [None] * size if rank == 0 else None
        start = time.monotonic()
        dist.gather_object(events, object_gather_list=results, dst=source, group=group)
        coordination["output_gather_seconds"] += time.monotonic() - start
        if results is None:
            return
        for rank_events in results:
            for key, token, finish, error in rank_events:
                if key not in tickets:
                    continue
                ticket, _, tokens = tickets[key]
                if error is not None:
                    ticket.fail(RequestError(error, 500))
                else:
                    if token >= 0:
                        tokens.append(token)
                    ticket.publish(tokens, finish)
                if finish is not None or error is not None:
                    del tickets[key]

    admission_errors = []
    try:
        while True:
            command = [None]
            if service is not None:
                while first_request is None and not stopping.is_set():
                    first_request = service.next_request(timeout=0.1)
                command[0] = stopping.is_set()
            dist.broadcast_object_list(command, src=source, group=group)
            if command[0]:
                break
            for outputs in llm.iter_output_batches(before_step=admit):
                publish(outputs)
    finally:
        if service is not None:
            service.close()
            for ticket, _, _ in tickets.values():
                ticket.fail(RequestError("model service is stopping", 503))
            if first_request is not None:
                first_request.fail(RequestError("model service is stopping", 503))
            print(json.dumps({"requests_by_dp": routing, **coordination}), flush=True)


def worker(dp_size, engine_rank, args):
    from examples._config import create_llm

    llm = create_llm(args.model, engine_rank, ep_size=args.ep, cp_size=args.cp,
                     max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens,
                     max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                     seed=args.seed)
    import torch
    import torch.distributed as dist
    from deepinfer.model_executor.parallel_utils.parallel_state import PG
    from deepinfer.sampling_params import SamplingParams

    group = PG.cpu_data_parallel_group()
    if dist.get_world_size(group) != dp_size or dist.get_rank(group) != engine_rank:
        raise RuntimeError("Native DP group differs from the benchmark topology")
    service = server = thread = None
    stopping = threading.Event()
    handlers = {}
    try:
        if engine_rank == 0:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
            engine = llm.llm_engine
            service = CompletionService(tokenizer, args.model_id, vocab_size=engine.model_config.get_vocab_size(),
                                        max_length=engine.model_config.max_model_len, max_pending=32,
                                        eos_token_ids=(engine.eos_id,))
            server = make_http_server(
                service, "127.0.0.1", args.port,
                request_timeout=args.request_timeout, max_body_bytes=8 << 20,
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            for sig in (signal.SIGINT, signal.SIGTERM):
                handlers[sig] = signal.signal(sig, lambda *_: stopping.set())
            print(f"DeepInfer is ready on 127.0.0.1:{args.port}", flush=True)
        with torch.inference_mode():
            drive(llm, dist, group, SamplingParams, service, stopping)
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
            thread.join()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        llm.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", default="Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8")
    parser.add_argument("--port", type=int, default=18538)
    parser.add_argument("--request-timeout", type=int, default=1200,
                        help="Maximum time to serve a request after it enters the queue")
    parser.add_argument("--ep", type=int, default=16)
    parser.add_argument("--cp", type=int, default=4)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=270336)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.93)
    parser.add_argument("--seed", type=int, default=827671776)
    args = parser.parse_args()
    if args.cp < 1 or args.ep < args.cp or args.ep % args.cp:
        parser.error("EP must be a positive multiple of CP")
    if args.request_timeout <= 0:
        parser.error("Request timeout must be positive")

    from examples._launch import launch_dp

    launch_dp(partial(worker, args=args), args.ep // args.cp)


if __name__ == "__main__":
    main()
