"""Keep an exact shared Engram replica on two NUMA domains of a second CPU package."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import logging
import os
from pathlib import Path

import torch.distributed as dist

from engram_npu_uva import AlignedSharedMapping, make_pointer_tables, register_host


NODES = (4, 5)
OWNER = 1


@dataclass
class Replica:
    fd: int
    mapping: AlignedSharedMapping
    pointers: tuple


def node_cpus(node):
    fields = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip().split(",")
    cpus = set()
    for field in fields:
        limits = [int(x) for x in field.split("-")]
        cpus.update(range(limits[0], limits[-1] + 1))
    return cpus


def copy_part(output, source, node):
    affinity = os.sched_getaffinity(0)
    os.sched_setaffinity(0, node_cpus(node))
    try:
        ctypes.memmove(output.data_ptr(), source.data_ptr(), source.numel())
    finally:
        os.sched_setaffinity(0, affinity)


def copy_table(mapping, source):
    nbytes = source.numel()
    split = nbytes // (2 * 65536) * 65536
    with ThreadPoolExecutor(max_workers=2) as workers:
        a = workers.submit(copy_part, mapping.bytes[:split], source[:split], NODES[0])
        b = workers.submit(copy_part, mapping.bytes[split:], source[split:], NODES[1])
        a.result()
        b.result()
    prefix = f"{mapping.address:x} "
    row = next((s for s in Path("/proc/self/numa_maps").read_text().splitlines() if s.startswith(prefix)), "")
    pages = {int(key[1:]): int(value) for w in row.split() if "=" in w
             for key, value in (w.split("=", 1),) if key.startswith("N") and key[1:].isdigit()}
    total = sum(pages.values())
    if not all(pages.get(node, 0) for node in NODES) or sum(pages.get(node, 0) for node in NODES) < 0.95 * total:
        raise RuntimeError(f"Unexpected Engram replica page placement: {pages}")
    return pages


def gather_state(group, error, value=None):
    states = [None] * group.world_size
    dist.all_gather_object(states, (error, value), group=group.cpu_group)
    failures = [(rank, message) for rank, (message, _) in enumerate(states) if message]
    if failures:
        raise RuntimeError(f"Engram replica setup failed: {failures}")
    return [value for _, value in states]


def create_or_refresh_replica(table, current, rows, width, device, label):
    group = table.group
    rank = group.rank_in_group
    if group.world_size != 16:
        raise ValueError("The replica trial is qualified for a 16-rank A3 group")

    fd = None
    mapping = None
    owner = None
    error = None
    if rank == OWNER:
        try:
            if current is not None:
                fd, mapping = current.fd, current.mapping
            else:
                fd = os.memfd_create("engram-shadow", 0)
                os.ftruncate(fd, table.nbytes)
                mapping = AlignedSharedMapping(fd, table.nbytes)
            pages = copy_table(mapping, table.bytes)
            owner = (os.getpid(), fd)
            logging.getLogger(__name__).info("TASK18 Engram host replica %s pages=%s", label, pages)
        except (OSError, RuntimeError, ValueError) as exc:
            if current is None and fd is not None:
                os.close(fd)
            error = str(exc)
    pid, owner_fd = gather_state(group, error, owner)[OWNER]

    replica = current
    error = None
    if rank % 2 and current is None:
        try:
            if rank != OWNER:
                fd = os.open(f"/proc/{pid}/fd/{owner_fd}", os.O_RDWR)
                mapping = AlignedSharedMapping(fd, table.nbytes)
            address = register_host(mapping.bytes)
            replica = Replica(fd, mapping, make_pointer_tables(address, rows, width, device))
        except (OSError, RuntimeError, ValueError) as exc:
            error = str(exc)
    gather_state(group, error)
    return replica
