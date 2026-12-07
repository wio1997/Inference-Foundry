#!/usr/bin/env python3
"""Check CPU NUMA placement after the real DeepInfer Engram UVA registration."""

import ctypes
import json
from multiprocessing import shared_memory
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from probe_shared_numa import allowed_nodes, bind_interleave, expand_id_list


def check_registration(shared, backend, ids, expected, rows, width, nodes):
    create_shared_memory = shared_memory.SharedMemory

    def allocate(*args, **kwargs):
        segment = create_shared_memory(*args, **kwargs)
        if nodes:
            try:
                bind_interleave(segment.buf, nodes)
            except BaseException:
                segment.unlink()
                segment.close()
                raise
        return segment

    with patch.object(shared_memory, "SharedMemory", allocate):
        owner = shared.SharedEngramUvaBuffer((rows, width), torch.bfloat16, ids.device, dist.group.WORLD)
    try:
        owner.tensor.copy_((torch.arange(rows) % 127 - 63).to(torch.bfloat16)[:, None])
        actual = backend.gather_dequantize_host_uva(owner, None, ids).cpu()
        if not torch.equal(actual, expected[:, None].expand_as(actual)):
            raise RuntimeError("Registered Engram UVA gather returned incorrect rows")

        address = ctypes.addressof(ctypes.c_char.from_buffer(owner.shm.buf))
        line = next(line for line in Path("/proc/self/numa_maps").read_text().splitlines()
                    if line.startswith(f"{address:x} "))
        pages = {int(node): int(count) for node, count in re.findall(r"\bN(\d+)=(\d+)\b", line)}
        page_kib = int(re.search(r"\bkernelpagesize_kB=(\d+)\b", line)[1])
        if sum(pages.values()) * page_kib * 1024 != rows * width * owner.tensor.element_size():
            raise RuntimeError("Page accounting does not cover the registered table")
        return {"policy": line.split()[1], "pages": pages, "page_kib": page_kib, "output_exact": True}
    finally:
        owner.close()


def main(node_spec):
    nodes = expand_id_list(node_spec)
    if len(nodes) < 2 or not set(nodes).issubset(allowed_nodes()):
        raise RuntimeError("At least two allowed NUMA nodes are required")
    first = nodes[0]
    local_cpus = expand_id_list(Path(f"/sys/devices/system/node/node{first}/cpulist").read_text())
    cpu = min(os.sched_getaffinity(0).intersection(local_cpus))
    os.sched_setaffinity(0, {cpu})
    torch.set_num_threads(1)
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expected a single isolated logical NPU")
    torch.npu.set_device(0)

    from deepinfer.ascend_910c.runtime import engram_shared

    rows, width = 1 << 17, 256
    ids_cpu = torch.randint(rows, (8192, 1), generator=torch.Generator().manual_seed(71931))
    expected = (ids_cpu[:, 0] % 127 - 63).to(torch.bfloat16)
    ids = ids_cpu.npu()
    backend = engram_shared.load_engram_backend()
    dist.init_process_group("gloo", init_method=f"file:///test/gloo-{os.getpid()}", rank=0, world_size=1)
    try:
        original = check_registration(engram_shared, backend, ids, expected, rows, width, [])
        interleaved = check_registration(engram_shared, backend, ids, expected, rows, width, nodes)
    finally:
        dist.destroy_process_group()
    print(json.dumps({"rows": rows, "width": width, "random_lookups": len(ids_cpu),
                      "requested_nodes": nodes, "pinned_cpu": cpu,
                      "control": original, "interleaved": interleaved}, indent=2))
    if not interleaved["policy"].startswith("interleave:") or set(interleaved["pages"]) != set(nodes):
        raise RuntimeError("Registered pages did not reach the selected NUMA nodes")
    if set(original["pages"]) == set(interleaved["pages"]) and original["pages"] == interleaved["pages"]:
        raise RuntimeError("Page placement did not change")


if __name__ == "__main__":
    main(*sys.argv[1:])
