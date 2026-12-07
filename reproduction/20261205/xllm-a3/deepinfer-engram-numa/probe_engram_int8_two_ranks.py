#!/usr/bin/env python3
"""Check two real DeepInfer registrations of shared INT8 rows and FP32 scales."""

import ctypes
import json
import os
from pathlib import Path
import re
import sys

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from probe_shared_numa import allowed_nodes, expand_id_list


def mapping(owner):
    buffer = owner.shm.buf
    address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
    line = next(line for line in Path("/proc/self/numa_maps").read_text().splitlines()
                if line.startswith(f"{address:x} "))
    entry = next(line for line in Path("/proc/self/maps").read_text().splitlines()
                 if line.startswith(f"{address:x}-"))
    pages = {int(node): int(count) for node, count in re.findall(r"\bN(\d+)=(\d+)\b", line)}
    page_kib = int(re.search(r"\bkernelpagesize_kB=(\d+)\b", line)[1])
    if sum(pages.values()) * page_kib * 1024 != len(buffer):
        raise RuntimeError("Page accounting does not cover the complete shared table")
    inode = int(entry.split(maxsplit=5)[4])
    if inode == 0:
        raise RuntimeError("Expected a shared backing inode")
    return {"policy": line.split()[1], "pages": pages, "page_kib": page_kib, "inode": inode}


def weights(row, width):
    columns = torch.arange(width)
    return ((row[:, None] + 3 * columns[None, :]) % 113 - 56).to(torch.int8)


def scales(row, groups):
    exponent = (row[:, None] + torch.arange(groups)[None, :]) % 7 - 3
    return torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent.to(torch.int32))


def measure(shared, backend, ids, expected, rows, width, rank):
    codes = shared.SharedEngramUvaBuffer((rows, width), torch.int8, ids.device, dist.group.WORLD)
    factors = None
    try:
        factors = shared.SharedEngramUvaBuffer((rows, width // 32), torch.float32, ids.device, dist.group.WORLD)
        end = rows * (rank + 1) // dist.get_world_size()
        start = rows * rank // dist.get_world_size()
        for first in range(start, end, 8192):
            last = min(first + 8192, end)
            row = torch.arange(first, last)
            codes.tensor[first:last].copy_(weights(row, width))
            factors.tensor[first:last].copy_(scales(row, width // 32))
        dist.barrier()
        actual = backend.gather_dequantize_host_uva(codes, factors, ids).cpu()
        if not torch.equal(actual, expected):
            raise RuntimeError(f"Rank {rank} returned incorrect INT8/FP32 Engram rows")
        # Fault in this rank's CPU page-table entries after both ranks wrote their shards.
        codes.tensor[:, 0].sum()
        factors.tensor[:, 0].sum()
        return {"rank": rank, "lookup_count": len(ids), "output_exact": True,
                "codes": mapping(codes), "scales": mapping(factors)}
    finally:
        if factors is not None:
            factors.close()
        codes.close()


def main(spec):
    from deepinfer.ascend_910c.runtime import engram_shared

    nodes = expand_id_list(spec)
    if len(nodes) < 2 or not set(nodes).issubset(allowed_nodes()):
        raise RuntimeError("Expected at least two allowed NUMA nodes")
    rank = int(os.environ["LOCAL_RANK"])
    available_cpus = os.sched_getaffinity(0)
    local_cpus = expand_id_list(Path(f"/sys/devices/system/node/node{nodes[0]}/cpulist").read_text())
    cpu = sorted(available_cpus.intersection(local_cpus))[rank]
    os.sched_setaffinity(0, {cpu})
    torch.set_num_threads(1)
    if torch.npu.device_count() != 2:
        raise RuntimeError("Expected two isolated logical NPUs")
    torch.npu.set_device(rank)
    backend = engram_shared.load_engram_backend()
    rows, width = 1 << 18, 256
    random_ids = torch.randint(rows, (8192,), generator=torch.Generator().manual_seed(71931 + rank))
    boundary = torch.tensor([0, rows // 2 - 1, rows // 2, rows - 1])
    ids = torch.cat((boundary, random_ids))
    expected = (weights(ids, width).float() * scales(ids, width // 32).repeat_interleave(32, dim=-1)).bfloat16()
    ids = ids[:, None].npu()

    dist.init_process_group("gloo")
    try:
        if dist.get_world_size() != 2:
            raise RuntimeError("Expected two Gloo ranks sharing one backing table")
        report = {"rows": rows, "width": width, "nodes": nodes, "arms": {}}
        flag = "DEEPINFER_910C_ENGRAM_NUMA_NODES"
        for label in ("default", "interleaved"):
            if label == "default":
                os.environ.pop(flag, None)
            else:
                os.environ[flag] = spec
            local = measure(engram_shared, backend, ids, expected, rows, width, rank)
            records = [None] * dist.get_world_size()
            dist.all_gather_object(records, local)
            report["arms"][label] = records
            for table in ("codes", "scales"):
                tables = [record[table] for record in records]
                if tables[0] != tables[1]:
                    raise RuntimeError(f"Ranks disagree on shared {table} backing or resident pages")
                pages = tables[0]["pages"]
                if label == "interleaved" and (
                    set(pages) != set(nodes) or max(pages.values()) - min(pages.values()) > 1
                ):
                    raise RuntimeError(f"Registered {table} pages are uneven: {pages}")
                if label == "default" and tables[0]["policy"] != "default":
                    raise RuntimeError(f"Unexpected policy in the unmodified {table} control")
        if rank == 0:
            print(json.dumps(report, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(*sys.argv[1:])
