"""Exercise the actual grouped indexer across changes to ACLGraph replay inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from probe_grouped_qli import (BLOCK, CANDIDATE_BLOCK_SIZE, CANDIDATE_TOPK_BLOCKS, DIM,
                               HEADS, TOPK, WINDOW, candidate_method)


def run(args):
    import torch_npu  # noqa: F401

    if torch.npu.device_count() != 1:
        raise RuntimeError("The scoped replay probe needs one leased logical device")
    torch.npu.set_device(0)
    torch.npu.manual_seed(23817)
    dev, widths, count = "npu:0", [5] * 4, 4
    ratio = args.ratio
    capacity = 34816 // ratio
    pages_per_table = capacity // BLOCK
    slots = pages_per_table * count
    coverage = [
        ("full", [32773, 32797, 32813, 32827]),
        ("half", [32837, 32785, 0, 0]),
        ("empty", [0, 0, 0, 0]),
        ("refilled", [32774, 32799, 32831, 32788]),
    ]
    if args.initial == "half":
        coverage[:2] = coverage[:2][::-1]
    offsets = torch.arange(count + 1, dtype=torch.int32, device=dev) * widths[0]
    dsa = SimpleNamespace(actual_seq_lengths_query=offsets,
                          seq_lens=torch.zeros(count, dtype=torch.int32, device=dev))
    keys = torch.randint(-99, 100, (slots, BLOCK, 1, DIM), dtype=torch.int8, device=dev)
    scales = (torch.rand((slots, BLOCK, 1), device=dev) * 0.045 + 0.015).half()
    table = torch.zeros((count, pages_per_table), dtype=torch.int32, device=dev)
    page_ids = torch.arange(slots, dtype=torch.int32, device=dev).view_as(table)
    q = torch.randn((sum(widths), HEADS, DIM), dtype=torch.bfloat16, device=dev)
    weights = torch.rand((sum(widths), HEADS), dtype=torch.bfloat16, device=dev)
    torch.ops.load_library(str(args.binding.resolve(strict=True)))
    ops = torch.ops.xllm_kernel
    ops.prepare_ascendc_v41_indexer()
    backend = SimpleNamespace(_prepare_v41_native_indexer=lambda: ops, index_n_heads=HEADS, index_head_dim=DIM,
                              index_topk=TOPK, sliding_window=WINDOW, candidate_source_layer_id=2,
                              candidate_topk_blocks=CANDIDATE_TOPK_BLOCKS, candidate_block_size=CANDIDATE_BLOCK_SIZE,
                              _v41_native_qli_witness=None)
    method = candidate_method(args.source)

    def update(lengths, shift):
        dsa.seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        table.copy_(page_ids.roll(shift, dims=1))
        for seq, length in enumerate(lengths):
            if not length:
                table[seq].zero_()

    def model():
        shared = SimpleNamespace(compress_ratio=ratio, index_cache=keys, index_scale=scales,
                                 index_block_table=table, native_indexer_metadata=None,
                                 native_candidate_blocks=None)
        return tuple(method(backend, layer, q, weights, dsa, widths, shared) for layer in (0, 2, 3))

    def interleave_prefill():
        width = 8192
        # A later cold wave runs eager native QLI and rewrites KV before it
        # reuses the captured verify graph.
        prefill = SimpleNamespace(
            seq_lens=torch.tensor([32768], dtype=torch.int32, device=dev),
            actual_seq_lengths_query=torch.tensor([0, width], dtype=torch.int32, device=dev),
        )
        cache = SimpleNamespace(compress_ratio=ratio, index_cache=keys, index_scale=scales,
                                index_block_table=table[:1], native_indexer_metadata=None,
                                native_candidate_blocks=None)
        keys[:pages_per_table].copy_(keys[pages_per_table:2*pages_per_table])
        scales[:pages_per_table].copy_(scales[pages_per_table:2*pages_per_table])
        prefill_query = torch.randn((width, HEADS, DIM), dtype=torch.bfloat16, device=dev)
        prefill_weights = torch.rand((width, HEADS), dtype=torch.bfloat16, device=dev)
        for layer in (0, 2, 3):
            method(backend, layer, prefill_query, prefill_weights, prefill, [width], cache)
        torch.npu.synchronize()

    print(json.dumps({"stage": "inputs", "ratio": ratio, "capacity": capacity, "initial": args.initial,
                      "prefill_interleave": args.prefill_interleave,
                      "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest()}), flush=True)
    update(coverage[0][1], 0)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        model()
    stream.synchronize()
    print(json.dumps({"stage": "capture_begin"}), flush=True)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        captured = model()
    torch.npu.synchronize()
    for shift, (name, lengths) in enumerate(coverage):
        if args.prefill_interleave and shift:
            print(json.dumps({"stage": "interleaved_prefill_begin", "before_phase": name}), flush=True)
            interleave_prefill()
            print(json.dumps({"stage": "interleaved_prefill_complete", "before_phase": name}), flush=True)
        update(lengths, shift)
        print(json.dumps({"stage": "replay_begin", "phase": name, "lengths": lengths, "table_roll": shift}), flush=True)
        graph.replay()
        torch.npu.synchronize()
        replay = [tensor.cpu() for tensor in captured]
        print(json.dumps({"stage": "replay_complete", "phase": name}), flush=True)
        if any(lengths):
            reference = [tensor.cpu() for tensor in model()]
            active = torch.tensor([n > 0 for n in lengths])
            same = [torch.equal(a[active].sort(dim=-1).values, b[active].sort(dim=-1).values)
                    for a, b in zip(replay, reference)]
        else:
            same = [None] * len(replay)
        count_invalid = [
            sum(int(torch.count_nonzero(tensor[slot] >= 0)) for slot, length in enumerate(lengths) if not length)
            for tensor in replay
        ]
        print(json.dumps({"stage": "replay_checked", "phase": name, "matches_eager_valid_rows": same,
                          "nonnegative_indices_in_padding": count_invalid}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("binding", type=Path)
    cli.add_argument("--ratio", type=int, choices=(1, 2), required=True)
    cli.add_argument("--initial", choices=("full", "half"), default="full")
    cli.add_argument("--prefill-interleave", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(args)
