"""Compare one shared Engram table with replicas on separate CPU packages."""

import ctypes
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from engram_npu_uva import AlignedSharedMapping, _acl, register_host
from engram_npu_uva_kernel import _gather_int8_e8m0
from probe_engram_lookup_shared import CHUNK, GROUP, LOOKUPS, TABLE_ROWS, WIDTH, compare


def first_touch(mapping, node):
    cpu_ranges = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip()
    cpus = set()
    for text in cpu_ranges.split(","):
        ends = [int(value) for value in text.split("-")]
        cpus.update(range(ends[0], ends[-1] + 1))
    original = os.sched_getaffinity(0)
    choices = original & cpus
    if not choices:
        raise ValueError(f"No permitted CPU in NUMA node {node}")
    os.sched_setaffinity(0, {min(choices)})
    try:
        generator = torch.Generator().manual_seed(1901)
        boundary = TABLE_ROWS * WIDTH
        mapping.bytes[:boundary].random_(0, 256, generator=generator)
        mapping.bytes[boundary:].random_(106, 135, generator=generator)
        mapping.bytes[boundary:boundary + 2] = torch.tensor([0, 255], dtype=torch.uint8)
    finally:
        os.sched_setaffinity(0, original)
    prefix = f"{mapping.address:x} "
    row = next(line for line in Path("/proc/self/numa_maps").read_text().splitlines() if line.startswith(prefix))
    pages = {int(key[1:]): int(value) for word in row.split() if "=" in word
             for key, value in (word.split("=", 1),) if key.startswith("N") and key[1:].isdigit()}
    if pages.get(node, 0) < 0.95 * sum(pages.values()) or not pages:
        raise ValueError(f"Table pages do not follow NUMA placement: {pages}")
    print(json.dumps({"placement_node": node, "page_counts": pages}), flush=True)


def make_reader(address, device):
    starts = range(0, TABLE_ROWS, CHUNK)
    base = TABLE_ROWS * WIDTH
    codes = torch.tensor([address + r * WIDTH for r in starts], dtype=torch.int64, device=device)
    scales = torch.tensor([address + base + r * (WIDTH // GROUP) for r in starts],
                          dtype=torch.int64, device=device)

    def read(indices, output):
        _gather_int8_e8m0[(LOOKUPS,)](
            codes, scales, indices, output, TABLE_ROWS, WIDTH, GROUP, CHUNK, num_warps=4,
        )

    return read


@torch.inference_mode()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    assert dist.get_world_size() == 16
    nbytes = TABLE_ROWS * (WIDTH + WIDTH // GROUP)
    paths = [Path(f"/output/numa-engram-{index}.mem") for index in range(2)]
    if rank == 0:
        for path in paths:
            with path.open("xb") as stream:
                stream.truncate(nbytes)
    dist.barrier()
    replica = rank % 2
    fds = [os.open(paths[k], os.O_RDWR) for k in range(replica + 1)]
    tables = [AlignedSharedMapping(fd, nbytes) for fd in fds]
    if rank == 0:
        first_touch(tables[0], 0)
    if rank == 1:
        first_touch(tables[1], 4)
    dist.barrier()
    addresses = [register_host(table.bytes) for table in tables]
    readers = [make_reader(address, device) for address in addresses]
    control, candidate = readers[0], readers[replica]
    output = torch.empty((LOOKUPS, WIDTH), dtype=torch.bfloat16, device=device)
    alternate = torch.empty_like(output)
    try:
        rng = torch.Generator().manual_seed(2903 + rank)
        for layout in ("uniform", "hot"):
            if layout == "uniform":
                ids = torch.randint(TABLE_ROWS, (LOOKUPS,), generator=rng)
            else:
                ids = torch.randint(64, (LOOKUPS,), generator=rng) * (TABLE_ROWS // 64)
            ids[:6] = torch.tensor([-1, TABLE_ROWS, CHUNK - 1, CHUNK, TABLE_ROWS - 1, 0])
            result = compare(control, candidate, rank, ids.to(device), output, alternate, True)
            result.update(layout=layout, replica=replica, table_bytes=nbytes)
            print(json.dumps(result), flush=True)
    finally:
        torch.npu.synchronize()
        for table, fd in zip(tables, fds, strict=True):
            rc = _acl().aclrtHostUnregister(ctypes.c_void_p(table.bytes.data_ptr()))
            os.close(fd)
            if rc:
                raise RuntimeError(f"aclrtHostUnregister rc={rc}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
