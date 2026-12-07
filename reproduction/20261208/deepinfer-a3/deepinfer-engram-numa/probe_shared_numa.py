#!/usr/bin/env python3
import ctypes
import json
import mmap
import os
from multiprocessing import shared_memory
from pathlib import Path
import re
import subprocess
import sys


def expand_id_list(spec):
    ids = set()
    for item in spec.strip().split(","):
        bounds = item.split("-", maxsplit=1)
        ids.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    return sorted(ids)


def allowed_nodes():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("Mems_allowed_list:"):
            return expand_id_list(line.split(":", maxsplit=1)[1])
    raise RuntimeError("Mems_allowed_list is absent")


def bind_interleave(region, nodes):
    libnuma = ctypes.CDLL("libnuma.so.1", use_errno=True)
    mbind = libnuma.mbind
    mbind.restype = ctypes.c_long
    mbind.argtypes = [
        ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int,
        ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong, ctypes.c_uint,
    ]
    bits_per_word = ctypes.sizeof(ctypes.c_ulong) * 8
    word_count = nodes[-1] // bits_per_word + 1
    mask = (ctypes.c_ulong * word_count)()
    for node in nodes:
        word, bit = divmod(node, bits_per_word)
        mask[word] |= 1 << bit
    address = ctypes.addressof(ctypes.c_char.from_buffer(region))
    mpol_interleave = 3
    if mbind(address, len(region), mpol_interleave, mask, word_count * bits_per_word + 1, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def first_touch(name, cpu):
    os.sched_setaffinity(0, {cpu})
    shared_path = Path("/dev/shm", name)
    page_size = os.sysconf("SC_PAGESIZE")
    with shared_path.open("r+b") as backing, mmap.mmap(backing.fileno(), 0) as region:
        region.madvise(mmap.MADV_HUGEPAGE)
        for offset in range(0, len(region), page_size):
            region[offset] = 1
        address = ctypes.addressof(ctypes.c_char.from_buffer(region))
        mapping = next(line for line in Path("/proc/self/numa_maps").read_text().splitlines()
                       if line.startswith(f"{address:x} "))
        policy = mapping.split()[1]
        pages = {int(node): int(count) for node, count in re.findall(r"\bN(\d+)=(\d+)\b", mapping)}
        mapped_page_kib = int(re.search(r"\bkernelpagesize_kB=(\d+)\b", mapping)[1])
        if sum(pages.values()) * mapped_page_kib * 1024 != len(region):
            raise RuntimeError("Page accounting does not cover the complete mapping")
        print(json.dumps({"policy": policy, "pages": pages, "page_kib": mapped_page_kib}))


def allocate_and_measure(size, cpu, nodes, interleave):
    segment = shared_memory.SharedMemory(create=True, size=size)
    try:
        if interleave:
            bind_interleave(segment.buf, nodes)
        output = subprocess.check_output(
            [sys.executable, __file__, "first-touch", segment.name, str(cpu)], text=True,
        )
        return json.loads(output)
    finally:
        segment.unlink()
        segment.close()


def main(node_spec=None):
    allowed = allowed_nodes()
    nodes = expand_id_list(node_spec) if node_spec else allowed
    if len(nodes) < 2 or not set(nodes).issubset(allowed):
        raise RuntimeError("At least two allowed NUMA nodes are required")
    local_node = nodes[0]
    local_cpus = expand_id_list(Path(f"/sys/devices/system/node/node{local_node}/cpulist").read_text())
    cpu = min(os.sched_getaffinity(0).intersection(local_cpus))
    size = 64 * 1024 ** 2
    control = allocate_and_measure(size, cpu, nodes, interleave=False)
    interleaved = allocate_and_measure(size, cpu, nodes, interleave=True)
    result = {"mapping_bytes": size, "allowed_nodes": allowed, "requested_nodes": nodes, "first_touch_cpu": cpu,
              "first_touch_cpu_node": local_node, "control": control, "interleaved": interleaved}
    print(json.dumps(result, indent=2))
    if set(control["pages"]) != {str(local_node)}:
        raise RuntimeError("Control first touch did not remain local")
    if not interleaved["policy"].startswith("interleave:") or set(interleaved["pages"]) != set(map(str, nodes)):
        raise RuntimeError("Shared interleave policy did not reach all allowed nodes")
    pages = list(interleaved["pages"].values())
    if max(pages) - min(pages) > 1:
        raise RuntimeError("Interleaved page distribution is uneven")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "first-touch":
        first_touch(sys.argv[2], int(sys.argv[3]))
    else:
        main(*sys.argv[1:])
