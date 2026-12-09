"""Bind the existing cold AISBench qualification to the isolated CANN 9.3 service."""

import argparse
from hashlib import sha256
from pathlib import Path
import re


BENCHMARK = "958a1dd379bf2add29f0667ecfe5d788db680bb22b7f0665d7dfc0afd40d6933"
STEADY = "6893ce5139426a24b013b0c436e9efa32c600defcf1e36583c0b0e9a5f8db58b"


def replace_pinned(path, digest, *replacements):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected scoring source: {path.name}")
    code = raw.decode()
    for old, new in replacements:
        if code.count(old) != 1:
            raise ValueError(f"Missing scoring anchor in {path.name}: {old}")
        code = code.replace(old, new, 1)
    compile(code, str(path), "exec")
    path.write_text(code)


def prepare(stage, image, prefill_sinkhorn=False):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Expected a pinned derivative image")
    runtime = stage / "runtime"
    benchmark_patches = [(
        "server['Image']==IMAGES[engine]",
        f"server['Image']==({image!r} if engine=='sglang' else IMAGES[engine])",
    )]
    if prefill_sinkhorn:
        benchmark_patches.extend((
            ("('vendor_hits','sglang_mhc_vendor112.py')", "('prefill_sinkhorn_hits','sglang_mhc_vendor112.py')"),
            ("if group=='vendor_hits':assert all(h['rows']",
             "if group=='prefill_sinkhorn_hits':assert all(h['implementation']=='sglang_triton' and h['rows']"),
        ))
    replace_pinned(runtime / "run_benchmark.py", BENCHMARK, *benchmark_patches)
    cache = '        "sglang_penalty133/ascend",\n'
    replace_pinned(
        runtime / "steady_activity.py", STEADY, (cache,
        cache + ''.join(f'        "cann93-output/{path}",\n' for path in (
            "triton_cache_dir", "torch_extensions_dir", "xdg_cache_home",
        ))),
    )
    retained = stage / "retained-runtime-evidence"
    for relative in (
        "baseline/sglang/server.log",
        "sglang_penalty133/mapping_audit",
        "sglang_penalty133/integration",
        "sglang_penalty133/projection_hits",
        "sglang_penalty133/smallHC_hits",
        "sglang_penalty133/empty_sparse_hits",
        "sglang_penalty133/vendor_hits",
        "combined_qli_validation",
    ):
        original = runtime / relative
        if original.exists():
            target = retained / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            original.rename(target)
        if relative.endswith("server.log"):
            original.parent.mkdir(parents=True, exist_ok=True)
            (stage / "server.log").symlink_to(original)
        else:
            original.mkdir(parents=True)
    if prefill_sinkhorn:
        (runtime / "sglang_penalty133/prefill_sinkhorn_hits").mkdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("image")
    parser.add_argument("--prefill-sinkhorn", action="store_true")
    args = parser.parse_args()
    prepare(args.stage, args.image, args.prefill_sinkhorn)
