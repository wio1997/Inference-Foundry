"""Compare the existing SGLang Engram lookup with two host-memory backends."""

import ctypes
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from engram_npu_uva import AlignedSharedMapping, _acl, register_host
from probe_engram_lookup_replica import first_touch, make_reader
from probe_engram_lookup_shared import CHUNK, GROUP, LOOKUPS, TABLE_ROWS, WIDTH, compare
from probe_engram_vmm_pair import Allocation


def open_vmm(nbytes, rank, root):
    library = ctypes.CDLL("/probe/libengram_host_vmm.so")
    if library.host_vmm_abi_version() != 3:
        raise RuntimeError("Unexpected host VMM ABI")
    library.host_shared_registered_alloc.argtypes = [
        ctypes.c_size_t, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(Allocation)
    ]
    library.host_shared_registered_free.argtypes = [ctypes.POINTER(Allocation)]
    library.host_shared_last_error.restype = ctypes.c_char_p
    allocation = Allocation()
    status = library.host_shared_registered_alloc(
        nbytes, rank, os.fsencode(root / "share"), int(rank == 0), ctypes.byref(allocation)
    )
    if status:
        raise RuntimeError(library.host_shared_last_error().decode())
    return library, allocation


@torch.inference_mode()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=150))
    assert dist.get_world_size() == torch.npu.device_count() == 16
    nbytes = TABLE_ROWS * (WIDTH + WIDTH // GROUP)
    root = Path("/output/engram-vmm")
    if rank == 0:
        root.mkdir()
        with (root / "registered.mem").open("xb") as stream:
            stream.truncate(nbytes)
    dist.barrier()
    fd = os.open(root / "registered.mem", os.O_RDWR)
    mapping = AlignedSharedMapping(fd, nbytes)
    if rank == 0:
        first_touch(mapping, 0)
        library, allocation = open_vmm(nbytes, rank, root)
        assert allocation.host_ptr is not None and allocation.size >= nbytes
        ctypes.memmove(allocation.host_ptr, mapping.address, nbytes)
        vmm_prefix = f"{allocation.host_ptr:x} "
        numa = next((s.split(maxsplit=1)[1] for s in Path("/proc/self/numa_maps").read_text().splitlines()
                     if s.startswith(vmm_prefix)), "")
        print(json.dumps({"vmm_owner_numa_maps": numa, "table_bytes": nbytes}), flush=True)
    dist.barrier()
    if rank != 0:
        library, allocation = open_vmm(nbytes, rank, root)
    registered_address = register_host(mapping.bytes)
    try:
        assert allocation.device_ptr is not None and allocation.size >= nbytes
        registered = make_reader(registered_address, device)
        vmm = make_reader(allocation.device_ptr, device)
        output = torch.empty((LOOKUPS, WIDTH), dtype=torch.bfloat16, device=device)
        alternate = torch.empty_like(output)
        rng = torch.Generator().manual_seed(2903 + rank)
        for layout in ("uniform", "hot"):
            if layout == "uniform":
                ids = torch.randint(TABLE_ROWS, (LOOKUPS,), generator=rng)
            else:
                ids = torch.randint(64, (LOOKUPS,), generator=rng) * (TABLE_ROWS // 64)
            ids[:6] = torch.tensor([-1, TABLE_ROWS, CHUNK - 1, CHUNK, TABLE_ROWS - 1, 0])
            indices = ids.to(device)
            for concurrent in (False, True):
                result = compare(registered, vmm, rank, indices, output, alternate, concurrent)
                if result is not None:
                    result.update(layout=layout, table_bytes=nbytes, backend_order=["registered", "vmm"])
                    print(json.dumps(result), flush=True)
        dist.barrier()
    finally:
        torch.npu.synchronize()
        status = _acl().aclrtHostUnregister(ctypes.c_void_p(mapping.address))
        os.close(fd)
        if rank != 0:
            free_status = library.host_shared_registered_free(ctypes.byref(allocation))
            if free_status:
                raise RuntimeError(library.host_shared_last_error().decode())
        if status:
            raise RuntimeError(f"Host unregister failed: {status}")
    dist.barrier()
    if rank == 0:
        free_status = library.host_shared_registered_free(ctypes.byref(allocation))
        if free_status:
            raise RuntimeError(library.host_shared_last_error().decode())
        (root / "registered.mem").unlink()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
