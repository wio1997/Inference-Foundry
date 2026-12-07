"""Check the candidate model method against a causal reference at the QLI boundary."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


BLOCK = 128
CONTEXT = 768
HEADS = 32
DIM = 128
TOPK = 512
WINDOW = 128
CANDIDATE_BLOCK_SIZE = 8
CANDIDATE_TOPK_BLOCKS = 2048


def candidate_method(path):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    backend = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Csa2AttentionBackend")
    method = next(node for node in backend.body if isinstance(node, ast.FunctionDef) and node.name == "_run_native_indexer")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    return scope[method.name]


def expected_rows(lengths, widths, ratio):
    rows = []
    for length, width in zip(lengths, widths, strict=True):
        for position in range(length - width + 1, length + 1):
            end = position // ratio
            rows.append(list(range(max(0, end - TOPK), end)))
    return rows


class ReferenceOps:
    def __init__(self, lengths, widths):
        self.lengths = lengths
        self.widths = widths
        self.metadata_calls = 0
        self.modes = []
        self.blocks = torch.arange(8, dtype=torch.int32)

    def quant_lightning_indexer_v2_metadata(self, offsets, committed, residual, heads, dim, topk, width, capacity, ratio):
        self.metadata_calls += 1
        assert offsets.tolist() == [0, self.widths[0], sum(self.widths)]
        assert committed.tolist() == [length // ratio for length in self.lengths]
        assert (None if residual is None else residual.tolist()) == (
            None if ratio == 1 else [length % ratio for length in self.lengths]
        )
        assert (heads, dim, topk, width, capacity) == (HEADS, DIM, TOPK, max(self.widths), CONTEXT)
        return torch.ones(1, dtype=torch.int32)

    def quant_lightning_indexer_v2(self, q, k, weights, qscale, kscale, offsets, committed, residual,
                                  table, metadata, candidates, topk, width, ratio, mode, candidate_count, candidate_size):
        assert q.dtype == k.dtype == torch.int8
        assert weights.dtype == qscale.dtype == kscale.dtype == torch.float16
        assert q.shape == (sum(self.widths), HEADS, DIM) and torch.all(q == 127)
        assert torch.allclose(qscale.float() * 127, torch.ones_like(qscale, dtype=torch.float32), atol=1e-3)
        assert table.shape == (len(self.widths), CONTEXT // BLOCK)
        assert (topk, width, candidate_count, candidate_size) == (
            TOPK, max(self.widths), CANDIDATE_TOPK_BLOCKS, CANDIDATE_BLOCK_SIZE
        )
        assert candidates is (self.blocks if mode == 2 else None)
        self.modes.append(mode)
        selected = torch.full((sum(self.widths), 1, TOPK), -1, dtype=torch.int32)
        for row, keys in enumerate(expected_rows(self.lengths, self.widths, ratio)):
            selected[row, 0, : len(keys)] = torch.tensor(keys, dtype=torch.int32)
        return selected, self.blocks if mode == 1 else None


def check(method, device, ratio, widths, native_ops):
    lengths = [CONTEXT * ratio, (CONTEXT - 32) * ratio + ratio - 1]
    offsets = torch.tensor([0, widths[0], sum(widths)], dtype=torch.int32, device=device)
    dsa = SimpleNamespace(actual_seq_lengths_query=offsets,
                          seq_lens=torch.tensor(lengths, dtype=torch.int32, device=device))
    pages = CONTEXT // BLOCK
    keys = torch.ones((pages, BLOCK, 1, DIM), dtype=torch.int8, device=device)
    scales = (1 + torch.arange(CONTEXT, dtype=torch.float32) / 1024).reshape(pages, BLOCK, 1)
    shared = SimpleNamespace(compress_ratio=ratio, index_cache=keys, index_scale=scales.to(device, torch.float16),
                             index_block_table=torch.arange(pages, device=device, dtype=torch.int32).repeat(len(widths), 1),
                             native_indexer_metadata=None, native_candidate_blocks=None)
    query = torch.ones((sum(widths), HEADS, DIM), dtype=torch.bfloat16, device=device)
    weights = torch.ones((sum(widths), HEADS), dtype=torch.bfloat16, device=device)
    ops = native_ops if native_ops is not None else ReferenceOps(lengths, widths)
    backend = SimpleNamespace(_prepare_v41_native_indexer=lambda: ops, index_n_heads=HEADS, index_head_dim=DIM,
                              index_topk=TOPK, sliding_window=WINDOW, candidate_source_layer_id=2,
                              candidate_topk_blocks=CANDIDATE_TOPK_BLOCKS, candidate_block_size=CANDIDATE_BLOCK_SIZE,
                              _v41_native_qli_witness=None)
    expected = expected_rows(lengths, widths, ratio)
    for layer in (0, 2, 3):
        if native_ops is not None:
            print(json.dumps({"calling_ratio": ratio, "query_widths": widths, "layer": layer,
                              "candidate_block_size": CANDIDATE_BLOCK_SIZE}), flush=True)
        selected = method(backend, layer, query, weights, dsa, widths, shared).cpu()
        assert selected.shape == (len(widths), max(widths), TOPK), tuple(selected.shape)
        offset = 0
        for sequence, width in enumerate(widths):
            for row in range(width):
                ids = selected[sequence, row].tolist()
                actual = sorted(index - WINDOW - width for index in ids if index >= 0)
                if actual != expected[offset]:
                    raise ValueError(f"C{ratio} {widths} layer {layer} row {offset}: "
                                     f"picked {len(actual)}, expected {len(expected[offset])} causal keys")
                offset += 1
            assert torch.all(selected[sequence, width:] == -1)
    if native_ops is None:
        assert ops.metadata_calls == 1 and ops.modes == [3, 1, 2]
    return {"ratio": ratio, "query_widths": widths, "layers": [0, 2, 3], "exact_causal_set": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--binding", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device, ops = "cpu", None
    if args.binding is not None:
        import torch_npu  # noqa: F401

        if torch.npu.device_count() != 1:
            raise ValueError("Exactly one logical NPU is required")
        torch.npu.set_device(0)
        device = "npu:0"
        torch.ops.load_library(str(args.binding.resolve(strict=True)))
        ops = torch.ops.xllm_kernel
        ops.prepare_ascendc_v41_indexer()
    method = candidate_method(args.source)
    cases = []
    for ratio in (1, 2):
        for widths in ([1, 1], [1, 5]):
            cases.append(check(method, device, ratio, widths, ops))
            print(json.dumps(cases[-1]), flush=True)
    print(json.dumps({"source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                      "device": device, "cases": cases}), flush=True)


if __name__ == "__main__":
    main()
