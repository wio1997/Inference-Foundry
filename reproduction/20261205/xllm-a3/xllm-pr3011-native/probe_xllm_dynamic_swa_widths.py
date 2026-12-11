"""Check whether runtime SWA table geometry can share Triton cache entries on A3."""

import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path


SOURCES = {
    "prefill_swa": ("9dc4fa20de92d49c6e5a0fed4424293b0976570c564d99c449047e4b47f12d13",
                    "_pack_prefill_swa_kernel", ("TABLE_ROW", "TABLE_WIDTH")),
    "private_swa": ("322e8d366f641040ff411b2a9d386fda71316deaf3107fa64daef7620a02a25f",
                    "_private_swa_metadata_kernel", ("TABLE_ROWS", "COLUMNS")),
}


def render(source_dir, candidate_dir):
    candidate_dir.mkdir()
    verified = {}
    for name, (digest, kernel, arguments) in SOURCES.items():
        raw = (source_dir / f"{name}.py").read_bytes()
        assert sha256(raw).hexdigest() == digest, name
        text = raw.decode()
        decoration = f"@triton.jit\ndef {kernel}("
        assert text.count(decoration) == 1
        text = text.replace(decoration, f"@triton.jit(do_not_specialize={list(arguments)!r})\ndef {kernel}(", 1)
        for argument in arguments:
            anchor = f"    {argument}: tl.constexpr,\n"
            assert text.count(anchor) == 1, argument
            text = text.replace(anchor, f"    {argument},\n", 1)
        compile(text, f"{name}.py", "exec")
        candidate = candidate_dir / f"{name}.py"
        candidate.write_text(text)
        verified[name] = {"base_sha256": digest, "candidate_sha256": sha256(candidate.read_bytes()).hexdigest()}
    return verified


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_device(original_dir, candidate_dir, cache):
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    rng = torch.Generator().manual_seed(1017)
    device = "npu:0"
    ring = torch.rand((16, 128, 1, 512), generator=rng).to(device=device, dtype=torch.bfloat16)
    kv = torch.rand((512, 1, 512), generator=rng).to(device=device, dtype=torch.bfloat16)
    shapes = ((518, 518), (519, 519), (520, 520), (521, 521), (519, 528))

    def cases(pack, private):
        outputs = []
        for width, stride in shapes:
            physical = torch.arange(2 * stride, dtype=torch.int32).view(2, stride).remainder(16).to(device)
            table = physical[:, :width]
            assert table.stride() == (stride, 1)
            # Include ring wrap, history/current overlap, and current-only pages.
            mapping = torch.tensor([[0, 0, width * 128 - 64, 72, 0, 160],
                                    [1, 64, width * 128 - 32, 96, 128, 192],
                                    [1, 128, width * 128, 96, 256, 192]],
                                   dtype=torch.int32, device=device)
            lengths = torch.tensor([width * 128 + 12, width * 128 - 49], dtype=torch.int32, device=device)
            got = (pack.pack_prefill_swa(kv, ring, table, mapping),
                   *private.private_swa_metadata(lengths, table, 4, 128, 128))
            torch.npu.synchronize()
            outputs.append(tuple(item.cpu() for item in got))
        return outputs

    def cache_entries():
        return {str(path.relative_to(cache)) for _, kernel, _ in SOURCES.values()
                for path in cache.rglob(f"{kernel}.ttir")}

    def run_variant(folder, label):
        modules = [load_source(folder / f"{name}.py", f"{label}_{name}") for name in SOURCES]
        before = cache_entries()
        outputs = cases(*modules)
        entries = cache_entries() - before
        assert entries, label
        cases(*modules)
        assert cache_entries() == before | entries, label
        return outputs, {kernel: sum(Path(item).name == f"{kernel}.ttir" for item in entries)
                         for _, kernel, _ in SOURCES.values()}

    with torch.inference_mode():
        original, static = run_variant(original_dir, "reference")
        candidate, dynamic = run_variant(candidate_dir, "candidate")
    for base_rows, candidate_rows in zip(original, candidate, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(base_rows, candidate_rows, strict=True))
    assert all(value == 1 for value in dynamic.values()), dynamic
    assert all(value == len(shapes) for value in static.values()), static
    return {"table_width_and_stride": shapes, "exact_outputs": True, "static_compiled_groups": static,
            "dynamic_compiled_groups": dynamic, "repeat_new_groups": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_dir", type=Path)
    parser.add_argument("candidate_dir", type=Path)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    verified = render(args.original_dir, args.candidate_dir)
    result = {} if args.render_only else run_device(args.original_dir, args.candidate_dir,
                                                   Path(os.environ["TRITON_CACHE_DIR"]))
    print(json.dumps({"sources": verified, **result}, indent=2, allow_nan=False))
