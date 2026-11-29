"""Register actual ACL allocation segments while preserving KV wire addresses."""

import argparse
import hashlib
from pathlib import Path


SOURCE_SHA = "575abe4c3032e5a2b536605c0f416506a5c509b2d68024302e5e3510d3606680"
OLD = "        return regions\n\n    def register_buffer_to_engine(self):"
NEW = '''        if os.environ.get("SGLANG_A3_PD_REGISTER_TORCH_SEGMENTS") == "1":
            # HIXL IPC exports allocations at their actual base. A KV tensor
            # can start inside the torch allocator's larger NPU segment.
            device = torch.npu.current_device()
            segments = [s for s in torch.npu.memory_snapshot() if s["device"] == device]
            backing = []
            for ptr, length in regions:
                registered = (ptr, length)
                for segment in segments:
                    start = segment["address"]
                    size = segment["total_size"]
                    if start <= ptr < start + size:
                        if ptr + length > start + size:
                            raise RuntimeError("PD KV region crosses an NPU allocation segment")
                        registered = (start, size)
                        break
                backing.append(registered)
            result = list(dict.fromkeys(backing))
            logger.info("A3 PD registration: %d logical KV regions, %d backing regions", len(regions), len(result))
            return result
        return regions

    def register_buffer_to_engine(self):'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA, args.source
    source = raw.decode()
    assert source.count(OLD) == 1
    result = source.replace(OLD, NEW, 1)
    compile(result, str(args.output), "exec")
    with args.output.open("x") as f:
        f.write(result)
    print(hashlib.sha256(result.encode()).hexdigest())


if __name__ == "__main__":
    main()
