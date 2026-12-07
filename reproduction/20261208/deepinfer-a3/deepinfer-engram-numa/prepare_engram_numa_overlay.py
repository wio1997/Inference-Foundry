"""Add an opt-in policy before the node leader publishes an Engram table."""

import argparse
from hashlib import sha256
from pathlib import Path


SOURCE_SHA256 = "39dcc4a8044d9ef49ba0e662dd2fa33026982f5cb98b7de97db4a1ddad8970e2"
FLAG = "DEEPINFER_910C_ENGRAM_NUMA_NODES"
POLICY = '''
def _numa_nodes(spec):
    nodes = set()
    for item in spec.strip().split(","):
        bounds = item.split("-", maxsplit=1)
        first, last = int(bounds[0]), int(bounds[-1])
        if first < 0 or last < first:
            raise ValueError(f"Invalid NUMA node range: {item}")
        nodes.update(range(first, last + 1))
    return nodes


def _interleave_shared_engram(region, spec):
    with open("/proc/self/status", encoding="ascii") as proc_status:
        allowed = next(line.split(":", maxsplit=1)[1] for line in proc_status
                       if line.startswith("Mems_allowed_list:"))
    allowed_nodes = _numa_nodes(allowed)
    nodes = allowed_nodes if spec == "all" else _numa_nodes(spec)
    if len(nodes) < 2 or not nodes.issubset(allowed_nodes):
        raise ValueError("Engram interleave needs at least two allowed memory nodes")

    libnuma = ctypes.CDLL("libnuma.so.1", use_errno=True)
    bind = libnuma.mbind
    bind.restype = ctypes.c_long
    bind.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int,
                    ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong, ctypes.c_uint]
    bits_per_word = ctypes.sizeof(ctypes.c_ulong) * 8
    mask = (ctypes.c_ulong * (max(nodes) // bits_per_word + 1))()
    for node in nodes:
        word, bit = divmod(node, bits_per_word)
        mask[word] |= 1 << bit
    address = ctypes.addressof(ctypes.c_char.from_buffer(region))
    mpol_interleave = 3
    # Keep the extra boundary bit required by the Linux mbind syscall.
    if bind(address, len(region), mpol_interleave, mask, len(mask) * bits_per_word + 1, 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))

'''


def replace_once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"Unexpected source anchor: {anchor!r}")
    return code.replace(anchor, replacement, 1)


def prepare(source, target):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unrecognized DeepInfer Engram source")
    code = replace_once(raw.decode(), "import ctypes\n", "import ctypes\nimport os\n")
    code = replace_once(code, "\nclass SharedEngramUvaBuffer:", POLICY + "\nclass SharedEngramUvaBuffer:")
    publish = "                payload = [self.shm.name]\n"
    insertion = (f"                numa_nodes = os.environ.get({FLAG!r})\n"
                 "                if numa_nodes:\n"
                 "                    _interleave_shared_engram(self.shm.buf, numa_nodes)\n")
    code = replace_once(code, publish, insertion + publish)
    compile(code, str(target), "exec")
    with target.open("x", encoding="utf-8") as output:
        output.write(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
