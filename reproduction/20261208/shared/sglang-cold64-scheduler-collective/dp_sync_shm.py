"""Map a single-host CPU row exchange for cooperating scheduler ranks."""

import ctypes as c
import mmap
import os


class SharedExchange:
    def __init__(self, library, path, ranks, width, *, create=False):
        self.lib = c.CDLL(str(library))
        self.lib.dp_sync_shm_size.argtypes = (c.c_uint32, c.c_uint32)
        self.lib.dp_sync_shm_size.restype = c.c_size_t
        self.lib.dp_sync_shm_init.argtypes = (c.c_void_p, c.c_size_t, c.c_uint32, c.c_uint32)
        self.lib.dp_sync_shm_init.restype = c.c_int
        self.lib.dp_sync_shm_exchange.argtypes = (c.c_void_p, c.c_uint32, c.c_void_p, c.c_void_p, c.c_uint32)
        self.lib.dp_sync_shm_exchange.restype = c.c_int
        size = self.lib.dp_sync_shm_size(ranks, width)
        if not size:
            raise ValueError("Invalid rank or row width")
        flags = os.O_RDWR | os.O_CLOEXEC
        if create:
            flags |= os.O_CREAT | os.O_EXCL
        fd = os.open(path, flags, mode=0o600)
        try:
            if create:
                os.ftruncate(fd, size)
            if os.fstat(fd).st_size != size:
                raise ValueError("Shared exchange has the wrong size")
            self.mapping = mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)
        self.address = c.addressof(c.c_char.from_buffer(self.mapping))
        if create:
            result = self.lib.dp_sync_shm_init(self.address, size, ranks, width)
            if result:
                self.close()
                raise OSError(result, os.strerror(result))

    def exchange(self, rank, input_address, output_address, wait_ms):
        result = self.lib.dp_sync_shm_exchange(self.address, rank, input_address, output_address, wait_ms)
        if result:
            raise OSError(result, os.strerror(result))

    def close(self):
        self.mapping.close()
