#!/usr/bin/env python3
"""Show whether a native Engram-style mmap retains flock after closing its fd."""

import argparse
import ctypes
import fcntl
import json
import mmap
import os
from pathlib import Path
import platform
import tempfile


def probe(path, explicit_unlock):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64,
    ]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    mapping_size = mmap.PAGESIZE
    with path.open("w+b") as writer:
        writer.truncate(mapping_size)
        fcntl.flock(writer, fcntl.LOCK_EX)
        # Use libc directly, with no Python mmap-owned duplicate descriptor.
        address = libc.mmap(None, mapping_size, mmap.PROT_READ | mmap.PROT_WRITE,
                            mmap.MAP_SHARED, writer.fileno(), 0)
        if address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap of the Engram fixture")
        if explicit_unlock:
            fcntl.flock(writer, fcntl.LOCK_UN)
    try:
        retained_fd = any(os.path.realpath(fd) == str(path) for fd in Path("/proc/self/fd").iterdir())
        if retained_fd:
            raise ValueError("The native mapping fixture left an open file descriptor")
        with path.open("r+b") as reader:
            try:
                fcntl.flock(reader, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"explicit_unlock": explicit_unlock, "reader_blocked": True}
            return {"explicit_unlock": explicit_unlock, "reader_blocked": False}
    finally:
        if libc.munmap(address, mapping_size):
            raise OSError(ctypes.get_errno(), "munmap of the Engram fixture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch.resolve(strict=True)) as work:
        results = [probe(Path(work) / str(unlock), unlock) for unlock in (False, True)]
    if [item["reader_blocked"] for item in results] != [True, False]:
        raise AssertionError("Unexpected shared mapping and flock behavior")
    print(json.dumps({
        "machine": platform.machine(),
        "fork_used": False,
        "native_mapping_alive_after_fd_close": True,
        "cases": results,
    }, indent=2))
