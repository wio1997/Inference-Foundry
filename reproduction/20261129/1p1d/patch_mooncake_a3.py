"""为固定 SGLang 镜像的 Mooncake 初始化线程绑定 Ascend 上下文。"""

import argparse
import hashlib
from pathlib import Path


SOURCE_SHA = "8289e24b41a82077b6f8038ec7750d5b122a4ffc6364cc89a2586b93b0846f8e"
ORIGINAL = '''        ret_value = run_with_deadline(
            lambda: self.engine.initialize(
                hostname,
                "P2PHANDSHAKE",
                protocol,
                device_name if device_name is not None else "",
            ),'''
PATCHED = '''        def initialize_on_current_thread():
            if protocol == "ascend":
                import torch

                # The deadline helper executes on a different thread. ACL
                # requires its device context on that thread before TE init.
                torch.npu.set_device(self.gpu_id)
                torch.empty(1, device=f"npu:{self.gpu_id}")
            return self.engine.initialize(
                hostname,
                "P2PHANDSHAKE",
                protocol,
                device_name if device_name is not None else "",
            )

        ret_value = run_with_deadline(
            initialize_on_current_thread,'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA, args.source
    text = raw.decode()
    assert text.count(ORIGINAL) == 1
    patched = text.replace(ORIGINAL, PATCHED, 1)
    compile(patched, str(args.output), "exec")
    with args.output.open("x") as f:
        f.write(patched)
    print(hashlib.sha256(patched.encode()).hexdigest())


if __name__ == "__main__":
    main()
