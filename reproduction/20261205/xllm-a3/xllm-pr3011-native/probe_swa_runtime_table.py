"""Compare exact A3 SWA rows and metadata across page-table shapes."""

import importlib.util
import json
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_descriptor_fixture(block, batch):
    cases = [(131, 127, 63), (1, 1, 35), (32771, 97, 151), (7, 0, 0)]
    rows = [(0, 0, 0, 0, 0, 0)]
    offset = 0
    for owner in range(batch):
        start, past, current = cases[owner]
        for page in range(0, past + current, block):
            rows.append((owner, page, start, past, offset, past + current))
        offset += current
    return rows, offset


def reference_pack(kv, ring, table, descriptors):
    block, dim = ring.size(1), ring.size(-1)
    width = table.size(1)
    out = torch.zeros((len(descriptors), block, 1, dim), dtype=kv.dtype)
    for i, (owner, page, start, past, input_start, length) in enumerate(descriptors):
        for row in range(block):
            relative = page + row
            if relative < past:
                position = start + relative
                mapped = max(0, int(table[owner, position // block % width]))
                out[i, row, 0].copy_(ring[mapped, position % block, 0])
            elif relative < length:
                out[i, row, 0].copy_(kv[input_start + relative - past])
    return out


def reference_private(seq_lens, table, width, window, block):
    batch = len(seq_lens)
    span = window + width
    pages = (span + block - 1) // block
    topk = (span + 127) // 128 * 128
    history = torch.full((batch, window), -1, dtype=torch.int64)
    positions = torch.full((batch * width, 1, topk), -1, dtype=torch.int32)
    lengths = torch.empty((batch * width, 1), dtype=torch.int32)
    private_lengths = torch.empty(batch, dtype=torch.int32)
    private_pages = torch.arange(batch * pages, dtype=torch.int32).view(batch, pages)
    for owner, total in enumerate(seq_lens):
        prefix = total - width
        for lane in range(window):
            pos = prefix - window + lane
            if pos >= 0:
                mapped = max(0, int(table[owner, (pos // block) % table.size(1)]))
                history[owner, lane] = mapped * block + pos % block
        start = min(max(window - prefix, 0), span)
        group = slice(owner * width, (owner + 1) * width)
        if total > 0:
            positions[group, 0, :span - start] = torch.arange(start, span, dtype=torch.int32)
        lengths[group] = span - start
        private_lengths[owner] = span if total > 0 else 0
    return history, positions, lengths, private_lengths, private_pages


@torch.inference_mode()
def main(module_dir):
    pack = load(module_dir / "prefill_swa.py")
    private = load(module_dir / "private_swa.py")
    count = torch.npu.device_count()
    if count != 1:
        raise RuntimeError(f"Expected exactly one visible logical Ascend device, found {count}")
    torch.npu.set_device(0)
    assert torch.npu.get_device_name(0) == "Ascend910_9382"
    block, dim, batch, window = 128, 512, 4, 128
    rows, count = build_descriptor_fixture(block, batch)
    descriptor = torch.tensor(rows, dtype=torch.int32, device="npu:0")
    ring = torch.arange(32 * block * dim, dtype=torch.int32).remainder_(97).to(torch.bfloat16).view(32, block, 1, dim)
    kv = torch.arange(count * dim, dtype=torch.int32).remainder_(53).to(torch.bfloat16).view(count, dim)
    gpu_ring, gpu_kv = (x.to("npu:0") for x in (ring, kv))
    checks = []
    for columns, pad in ((1, 0), (2, 3), (5, 1), (13, 0), (65, 2)):
        backing = torch.arange(batch * (columns + pad), dtype=torch.int32).remainder_(32).view(batch, columns + pad)
        table = backing[:, :columns]
        gpu_table = backing.to("npu:0")[:, :columns]
        actual = pack.pack_prefill_swa(gpu_kv, gpu_ring, gpu_table, descriptor)
        assert torch.equal(actual.cpu(), reference_pack(kv, ring, table, rows))
        for width in (1, 5):
            values = [0, width, 129, 131077]
            seq_lens = torch.tensor(values, dtype=torch.int32, device="npu:0")
            actual = private.private_swa_metadata(seq_lens, gpu_table, width, window, block)
            expected = reference_private(values, table, width, window, block)
            assert len(actual) == len(expected)
            assert all(torch.equal(a.cpu(), e) for a, e in zip(actual, expected))
        checks.append({"table_width": columns, "table_row_stride": gpu_table.stride(0), "exact": True})
    print(json.dumps({"cases": checks, "pack_cases": len(checks), "private_metadata_cases": 2 * len(checks)}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
