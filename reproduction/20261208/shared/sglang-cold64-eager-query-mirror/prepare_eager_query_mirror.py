"""Reuse the paired host query offsets during eager, non-CP Prefill."""

import argparse
import ast
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

from prepare_graph_query_readback import BACKEND, ORIGINAL, WITHOUT_READBACK


GRAPH_BACKEND = "1f0cced3bc1d48ba502ddde2877433844038e1470c4a95840a38aa4fb93505ef"
READ = "cu_cpu=buf.cu.cpu()"
MIRROR = """cu_cpu = None
if (not self.graph_mode and fb.forward_mode.is_extend_without_speculative()
        and getattr(fb, 'attn_cp_metadata', None) is None
        and not getattr(fb, 'dsv4_cp_metadata_prepared', False)):
    cu_cpu = getattr(fm, 'actual_seq_lengths_q_pa_cpu', None)
if cu_cpu is None or cu_cpu.device.type != 'cpu' or cu_cpu.numel() < bs + 1:
    cu_cpu = buf.cu.cpu()
else:
    cu_cpu = cu_cpu[:bs + 1]"""


def transform(original):
    line, = (line for line in original.splitlines() if line.strip() == READ)
    padding = line[:len(line) - len(line.lstrip())]
    replacement = "\n".join(padding + part for part in MIRROR.splitlines())
    return original.replace(line, replacement, 1)


def render(backend):
    raw = backend.read_bytes()
    source_hash = sha256(raw).hexdigest()
    original = {BACKEND: ORIGINAL, GRAPH_BACKEND: WITHOUT_READBACK}[source_hash]
    source = raw.decode()
    assert source.count(original) == source.count(READ) == 1
    code = source.replace(original, transform(original), 1)
    ast.parse(code)
    return code


class Offsets:
    def __init__(self, values, device="cpu", copy_allowed=True):
        self.values = values
        self.device = SimpleNamespace(type=device)
        self.copy_allowed = copy_allowed
        self.read_count = 0

    def numel(self):
        return len(self.values)

    def cpu(self):
        assert self.copy_allowed
        self.read_count += 1
        return Offsets(self.values)

    def __getitem__(self, key):
        return Offsets(self.values[key], self.device.type)

    def __sub__(self, other):
        assert len(self.values) == len(other.values)
        return Offsets([a - b for a, b in zip(self.values, other.values)])

    def max(self):
        return SimpleNamespace(item=lambda: max(self.values))


def verify(code):
    original, = (source for source in (ORIGINAL, WITHOUT_READBACK) if transform(source) in code)
    baseline = compile(dedent(original), "<baseline-query-width>", "exec")
    candidate = compile(dedent(transform(original)), "<candidate-query-width>", "exec")
    checks = 0
    used_mirror = 0
    for mode, cp, cp_prepared, lengths, mirror in product(
        ("prefill", "verify", "graph_verify", "graph_decode"),
        (False, True), (False, True),
        ([], [8192], [32], [0, 5, 13], [2048, 8192, 8191]),
        ("exact", "padded", "absent", "short", "device"),
    ):
        graph = mode.startswith("graph_")
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        host = {
            "exact": Offsets(offsets),
            "padded": Offsets(offsets + [offsets[-1] + 10000]),
            "absent": None,
            "short": Offsets(offsets[:-1]),
            "device": Offsets(offsets, "npu"),
        }[mirror]
        context = {
            "self": SimpleNamespace(graph_mode=graph, _dsv4_graph_tokens_per_req=5),
            "fb": SimpleNamespace(
                forward_mode=SimpleNamespace(
                    is_extend_without_speculative=lambda: mode == "prefill",
                    is_target_verify=lambda: mode.endswith("verify"),
                ),
                attn_cp_metadata=object() if cp else None,
                dsv4_cp_metadata_prepared=cp_prepared,
            ),
            "fm": SimpleNamespace(actual_seq_lengths_q_pa_cpu=host),
            "bs": len(lengths),
        }
        old = dict(context, buf=SimpleNamespace(cu=Offsets(offsets, "npu")))
        mirror_used = mode == "prefill" and not cp and not cp_prepared and mirror in ("exact", "padded")
        new = dict(context, buf=SimpleNamespace(cu=Offsets(offsets, "npu", not mirror_used)))
        exec(baseline, old)
        exec(candidate, new)
        assert new["max_q"] == old["max_q"]
        assert new["buf"].cu.read_count == old["buf"].cu.read_count - int(mirror_used)
        checks += 1
        used_mirror += int(mirror_used)
    return {"query_width_checks": checks, "host_mirror_cases_without_device_read": used_mirror}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    code = render(args.backend)
    proof = verify(code)
    args.output.write_text(code)
    print(json.dumps({**proof, "backend_sha256": sha256(code.encode()).hexdigest()}, indent=2))
