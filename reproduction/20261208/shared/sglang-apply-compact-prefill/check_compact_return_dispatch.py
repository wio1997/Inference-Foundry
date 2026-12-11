"""Check the rendered production TP4 dispatch with shaped tensors and no allocation."""

import argparse
from contextlib import contextmanager
import json
from math import prod
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from stage_compact_prefill import SHARD, render


class Shape:
    def __init__(self, shape, dtype, device="npu:0", band=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.band = band
        self.recorded = []

    def record_stream(self, stream):
        self.recorded.append(stream)

    def new_empty(self, shape):
        return Shape(shape, self.dtype, self.device)

    def numel(self):
        return prod(self.shape)

    def element_size(self):
        assert self.dtype == "bf16"
        return 2

    def view(self, *size):
        assert prod(size) == self.numel()
        return self.new_empty(size)

    reshape = view

    def permute(self, *axes):
        return self.new_empty(tuple(self.shape[axis] for axis in axes))

    def view_as(self, other):
        return self.view(*other.shape)

    def copy_(self, other):
        assert self.shape == other.shape and self.dtype == other.dtype
        if self.band:
            assert self.band == other.band
        return self

    def contiguous(self):
        return self

    def __getitem__(self, selection):
        shape, band = [], None
        keys = selection if isinstance(selection, tuple) else (selection,)
        for key, width in zip(keys, self.shape):
            if isinstance(key, int):
                assert 0 <= key < width
                band = (key * 2, key * 2 + 2)
                continue
            first, stop, step = key.indices(width)
            shape.append(len(range(first, stop, step)))
            if (first, stop) != (0, width):
                band = (first, stop)
        shape.extend(self.shape[len(keys):])
        return Shape(shape, self.dtype, self.device, band=band)


class DeviceStream:
    def __init__(self):
        self.predecessors = []

    def wait_stream(self, previous):
        self.predecessors.append(previous)


class Operators:
    def __init__(self):
        self.calls = []
        self.group = object()
        self.stream = DeviceStream()

    def empty(self, shape, *, device, dtype):
        return Shape(shape, dtype, device)

    def exchange(self, result, sender, *, group):
        assert group is self.group
        assert result.shape == sender.shape
        self.calls.append(("all_to_all", result.shape))

    def gather(self, result, weights, *, group):
        assert group is self.group
        assert result.shape == (8, 1024, 4096)
        assert weights.shape == (2, 1024, 4096)
        self.calls.append(("all_gather", result.shape))

    def einsum(self, equation, input_tensor, weight):
        assert equation == "tgd,grd->tgr"
        assert input_tensor.shape == (2048, 2, 4096)
        assert weight.shape == (2, 1024, 4096)
        assert input_tensor.band == weight.band
        self.calls.append(("wo_a", weight.band))
        return Shape((2048, 2, 1024), "bf16", band=weight.band)

    def sparse(self, q, **kwargs):
        assert q.shape == (2048, 64, 512)
        assert kwargs["cmp_sparse_indices"].shape == (2048, 1, 512)
        self.calls.append(("sparse", q.shape))
        return q.new_empty(q.shape), None

    def inverse_rope(self, values, rows):
        assert values.shape == (2048, 64, 512)
        self.calls.append(("inverse_rope", (rows.start, rows.stop)))

    @contextmanager
    def import_adapters(self):
        torch = ModuleType("torch")
        dist = ModuleType("torch.distributed")
        torch.distributed = dist
        torch.bfloat16, torch.float32, torch.int32 = "bf16", "f32", "i32"
        torch.empty, torch.einsum = self.empty, self.einsum
        torch.npu = SimpleNamespace(current_stream=lambda device: self.stream)
        dist.all_to_all_single, dist.all_gather_into_tensor = self.exchange, self.gather
        modules = {"torch": torch, "torch.distributed": dist}
        saved = {name: sys.modules.get(name) for name in modules}
        sys.modules.update(modules)
        try:
            yield torch
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name)
                else:
                    sys.modules[name] = module


def device_contract(source):
    operations = Operators()
    local = Shape((2048, 64, 512), "bf16")
    head = Shape((8192, 16, 512), "bf16")
    weights = Shape((2048, 4096), "bf16")
    sink = Shape((64,), "f32")
    sparse_args = {
        "cmp_ratio": 2,
        "ori_kv": head,
        "cmp_kv": head,
        "cmp_sparse_indices": Shape((8192, 1, 512), "i32"),
        "ori_sparse_indices": None,
        "ori_topk_length": None,
    }
    metadata = dict.fromkeys(("cu", "seq", "cseq", "residual", "metadata"))

    with operations.import_adapters():
        scope = {"__name__": "rendered_smla_query_parallel"}
        exec(compile(source, SHARD.as_posix(), "exec"), scope)
        scope["COMPACT_ENABLED"] = True
        workspace = scope["Workspace"](local.device)
        ctx = dict(workspace=workspace, plans={2: metadata}, rank=3, group=operations.group)
        run = scope["run"]
        assert run(operations, None, head, sink, sparse_args) is None
        assert workspace.bytes == 0

        result = run(operations, ctx, local, sink, sparse_args, local_query=True,
                     compact_wo_a=(weights, operations.inverse_rope))
        assert result.shape == (8192, 2, 1024)
        assert workspace.bytes == 96 * 2**20 and workspace.qrecv is None
        assert operations.calls == [
            ("sparse", (2048, 64, 512)),
            ("all_gather", (8, 1024, 4096)),
            ("inverse_rope", (6144, 8192)),
            ("wo_a", (0, 2)), ("wo_a", (2, 4)), ("wo_a", (4, 6)), ("wo_a", (6, 8)),
            ("all_to_all", (8192, 2, 1024)),
        ]
        compact_storage = workspace.return_buffer
        previous = operations.stream
        operations.stream = DeviceStream()
        operations.calls.clear()
        second = run(operations, ctx, local, sink, sparse_args, local_query=True,
                     compact_wo_a=(weights, operations.inverse_rope))
        assert second is not result and workspace.return_buffer is compact_storage
        assert operations.stream.predecessors == [previous] and not workspace.busy

        operations.calls.clear()
        assert run(operations, ctx, local, sink, sparse_args, local_query=True).shape == head.shape
        assert workspace.bytes == 128 * 2**20 and workspace.qrecv is None
        assert compact_storage.recorded == [operations.stream]
        assert operations.calls == [("sparse", (2048, 64, 512)), ("all_to_all", head.shape)]
        operations.calls.clear()
        assert run(operations, ctx, head, sink, sparse_args).shape == head.shape
        assert workspace.bytes == 384 * 2**20
        assert operations.calls == [("all_to_all", head.shape), ("sparse", (2048, 64, 512)),
                                    ("all_to_all", head.shape)]

        scope["COMPACT_ENABLED"] = False
        default = scope["Workspace"](head.device)
        assert default.bytes == 384 * 2**20

    return {"compact_only_scratch_mib": 96, "local_query_mixed_scratch_mib": 128,
            "mixed_with_head_exchange_scratch_mib": 384, "default_scratch_mib": 384,
            "rank3_inverse_rope_rows": [6144, 8192], "peer_bands": [[0, 2], [2, 4], [4, 6], [6, 8]],
            "scratch_reuse_after_stream_change": True, "original_local_and_head_paths": True}


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("source_root", type=Path)
    source_root = arguments.parse_args().source_root
    changes = render(source_root)
    print(json.dumps({"scope": "CPU shape-only fixture of actual rendered source. No device math.",
                      "three_pinned_sources_compiled": True, **device_contract(changes[SHARD])}, indent=2))
