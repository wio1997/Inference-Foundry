"""Stack a deny-only filter so glibc falls back to clone on the build image."""

import ctypes as c
import errno
import os
import sys


class SockFilter(c.Structure):
    _fields_ = [("code", c.c_ushort), ("jt", c.c_ubyte), ("jf", c.c_ubyte), ("k", c.c_uint)]


class SockFprog(c.Structure):
    _fields_ = [("length", c.c_ushort), ("instructions", c.POINTER(SockFilter))]


def require_glibc_fallback():
    assert os.uname().machine == "aarch64"
    libc = c.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [c.c_int] + [c.c_ulong] * 4
    libc.syscall.restype = c.c_long
    pr_set_no_new_privs, pr_set_seccomp, filter_mode = 38, 22, 2
    bpf_load_nr, bpf_equal, bpf_return = 0x20, 0x15, 0x06
    deny_errno, pass_to_existing_filters = 0x00050000, 0x7FFF0000
    aarch64_clone3 = 435
    instructions = (SockFilter * 4)(
        SockFilter(bpf_load_nr, 0, 0, 0),
        SockFilter(bpf_equal, 0, 1, aarch64_clone3),
        SockFilter(bpf_return, 0, 0, deny_errno | errno.ENOSYS),
        SockFilter(bpf_return, 0, 0, pass_to_existing_filters),
    )
    program = SockFprog(len(instructions), instructions)
    for option, arg2, arg3 in (
        (pr_set_no_new_privs, 1, 0),
        (pr_set_seccomp, filter_mode, c.addressof(program)),
    ):
        if libc.prctl(option, arg2, arg3, 0, 0):
            raise OSError(c.get_errno(), os.strerror(c.get_errno()))
    if libc.syscall(aarch64_clone3, c.c_void_p(), c.c_size_t()) != -1 or c.get_errno() != errno.ENOSYS:
        raise RuntimeError("clone3 must remain denied with ENOSYS")
    pid = os.posix_spawn("/bin/true", ["true"], {})
    if os.waitpid(pid, 0)[1] != 0:
        raise RuntimeError("glibc process creation did not recover")


if __name__ == "__main__":
    require_glibc_fallback()
    os.execvp(sys.argv[1], sys.argv[1:])
