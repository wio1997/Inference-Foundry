"""Verify owner publication and device reads in two CANN 9.2 processes."""

import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


GIB = 1 << 30
PAYLOAD = bytes(range(256)) * 16
DEVICE_TO_HOST = 2
LOOKUP_ROWS, LOOKUP_WIDTH, LOOKUP_GROUP = 32, 256, 32
LOOKUP_IDS = (0, 2, 31, 17, -1, 32)


class Allocation(ctypes.Structure):
    _fields_ = [("host_ptr", ctypes.c_void_p), ("device_ptr", ctypes.c_void_p),
                ("size", ctypes.c_size_t), ("token", ctypes.c_uint64)]


def wait_for(path):
    deadline = time.monotonic() + 60
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(path.name)
        time.sleep(0.1)


def inference_lookup(allocation, rank, owner):
    import torch

    from engram_npu_uva import gather, make_pointer_tables

    cols = LOOKUP_WIDTH
    groups = cols // LOOKUP_GROUP
    codes = bytes((row * 17 + col) % 256 for row in range(LOOKUP_ROWS) for col in range(cols))
    scales = bytes(126 + (row + group) % 3 for row in range(LOOKUP_ROWS) for group in range(groups))
    if owner:
        assert allocation.host_ptr and allocation.size >= len(codes) + len(scales)
        ctypes.memmove(allocation.host_ptr, codes + scales, len(codes) + len(scales))
    device = torch.device("npu", rank)
    pointers = make_pointer_tables(allocation.device_ptr, LOOKUP_ROWS, cols, device)
    ids = torch.tensor(LOOKUP_IDS, dtype=torch.int64, device=device)
    observed = gather(*pointers, ids, cols, total_rows=LOOKUP_ROWS).cpu()
    expected = torch.zeros((len(LOOKUP_IDS), cols), dtype=torch.bfloat16, device="cpu")
    for i, row in enumerate(LOOKUP_IDS):
        if 0 <= row < LOOKUP_ROWS:
            values = []
            for col in range(cols):
                code = codes[row * cols + col]
                signed = code if code < 128 else code - 256
                exponent = scales[row * groups + col // LOOKUP_GROUP] - 127
                values.append(signed * 2.0 ** exponent)
            expected[i] = torch.tensor(values, dtype=torch.bfloat16, device="cpu")
    if not torch.equal(observed.view(torch.int16), expected.view(torch.int16)):
        raise RuntimeError(f"Engram lookup differs at the BF16 bit level on rank {rank}")
    return observed.view(torch.int16).numpy().tobytes()


def worker(rank, root, method):
    import torch
    import torch_npu  # noqa: F401

    assert torch.npu.device_count() == 2
    torch.npu.set_device(rank)
    library = ctypes.CDLL("/probe/libengram_host_vmm.so")
    assert library.host_vmm_abi_version() == 3
    library.host_shared_registered_alloc.argtypes = [
        ctypes.c_size_t, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(Allocation)
    ]
    library.host_shared_registered_free.argtypes = [ctypes.POINTER(Allocation)]
    library.host_shared_last_error.restype = ctypes.c_char_p
    owner = rank == 0
    ready, released = root / "owner.ready", root / "peer.released"
    if not owner:
        wait_for(ready)
    allocation = Allocation()
    rc = library.host_shared_registered_alloc(
        GIB, rank, os.fsencode(root / "share"), int(owner), ctypes.byref(allocation)
    )
    if rc:
        raise RuntimeError(library.host_shared_last_error().decode())
    try:
        if method == "lookup":
            result = inference_lookup(allocation, rank, owner)
            if owner:
                ready.touch()
        else:
            acl = ctypes.CDLL("libascendcl.so")
            acl.aclrtMemcpy.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
            ]
            if owner:
                assert allocation.host_ptr
                ctypes.memmove(allocation.host_ptr, PAYLOAD, len(PAYLOAD))
                ready.touch()
            output = ctypes.create_string_buffer(len(PAYLOAD))
            rc = acl.aclrtMemcpy(output, len(PAYLOAD), allocation.device_ptr, len(PAYLOAD), DEVICE_TO_HOST)
            if rc:
                raise RuntimeError(f"aclrtMemcpy device-to-host returned {rc} on rank {rank}")
            result = output.raw
            assert result == PAYLOAD
    finally:
        if owner and ready.exists():
            wait_for(released)
        torch.npu.synchronize()
        rc = library.host_shared_registered_free(ctypes.byref(allocation))
        if rc:
            raise RuntimeError(library.host_shared_last_error().decode())
        if not owner:
            released.touch()
    print(json.dumps({"rank": rank, "device_read_sha256": sha256(result).hexdigest(),
                      "method": method, "allocation_released": True}), flush=True)


def run(method):
    with tempfile.TemporaryDirectory(dir="/probe", prefix="pair.") as temp:
        root = Path(temp)
        processes = []
        try:
            for rank in (0, 1):
                processes.append(subprocess.Popen([
                    sys.executable, "-B", str(Path(__file__).resolve()), "--rank", str(rank),
                    "--directory", str(root), "--method", method,
                ]))
            codes = [process.wait(timeout=100) for process in processes]
            if any(codes):
                raise RuntimeError(f"VMM probe exit codes: {codes}")
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=(0, 1))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--method", choices=("memcpy", "lookup"), default="memcpy")
    args = parser.parse_args()
    if args.rank is None:
        run(args.method)
    else:
        worker(args.rank, args.directory, args.method)
