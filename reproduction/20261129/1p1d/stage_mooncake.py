"""从固定 A3 donor 镜像提取 Mooncake 到任务目录，并在 SGLang 镜像内核对加载。"""

import argparse
import hashlib
from pathlib import Path
import subprocess


DONOR = "sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c"
SGLANG = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
ENGINE_SHA = "e29b3e29379883050d2e6e925755fdf8c01da8f91ede2c026b2a6da3ff7335bc"

EXTRACT = r"""set -euo pipefail
site=/usr/local/python3.12.16/lib/python3.12/site-packages
cp -a "$site/mooncake" "$site/mooncake_transfer_engine.libs" /out/
mkdir -p /out/lib
ldd "$site/mooncake/engine.so" | awk '/libibverbs|libnl-|librdmacm/ && $3 ~ /^\// {print $3}' |
  while IFS= read -r file; do cp -L "$file" "/out/lib/$(basename "$file")"; done
"""

VERIFY = r"""set -e
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export PYTHONPATH=/out:/sgl-workspace/sglang/python
export LD_LIBRARY_PATH=/out/lib:${LD_LIBRARY_PATH:-}
python3 -c 'from mooncake.engine import TransferEngine; assert hasattr(TransferEngine, "batch_register_memory"); assert hasattr(TransferEngine, "get_rpc_port"); print("MOONCAKE_ABI_OK")'
"""


def run(image, path, code, readonly):
    mode = ",readonly" if readonly else ""
    subprocess.run([
        "docker", "run", "--rm", "--network", "none", "--runtime", "runc", "--cpus", "1", "--memory", "2g",
        "--mount", f"type=bind,src={path},dst=/out{mode}", "--entrypoint", "bash", image, "-lc", code,
    ], check=True, timeout=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    runtime = args.runtime.resolve(strict=True)
    assert (runtime / "assets-state.json").is_file(), runtime
    target = runtime / "mooncake-dependency"
    target.mkdir(exist_ok=False)
    run(DONOR, target, EXTRACT, readonly=False)
    with (target / "mooncake/engine.so").open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    assert digest.hexdigest() == ENGINE_SHA
    run(SGLANG, target, VERIFY, readonly=True)
    print(f"Mooncake 0.3.13 engine.so SHA-256 {ENGINE_SHA}")


if __name__ == "__main__":
    main()
