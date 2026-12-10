"""Keep graph query width fixed without synchronizing the query-offset tensor."""

import argparse
import ast
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace


BACKEND = "c5f1f7d9c1933db385be0a74e3d68b9dbf261e948c05d411694aecdaa044075a"
ORIGINAL = """            cu_cpu=buf.cu.cpu()
            max_q=int((cu_cpu[1:]-cu_cpu[:-1]).max().item()) if bs else 0
            if self.graph_mode:
                max_q=self._dsv4_graph_tokens_per_req if fb.forward_mode.is_target_verify() else 1
"""
WITHOUT_READBACK = """            if self.graph_mode:
                max_q=self._dsv4_graph_tokens_per_req if fb.forward_mode.is_target_verify() else 1
            else:
                cu_cpu=buf.cu.cpu()
                max_q=int((cu_cpu[1:]-cu_cpu[:-1]).max().item()) if bs else 0
"""


def render(backend):
    raw = backend.read_bytes()
    assert sha256(raw).hexdigest() == BACKEND
    source = raw.decode()
    assert source.count(ORIGINAL) == source.count("buf.cu.cpu()") == 1
    code = source.replace(ORIGINAL, WITHOUT_READBACK, 1)
    ast.parse(code)
    return code


def verify(code):
    # Execute the emitted branch so the check also catches a misplaced .cpu().
    assert code.count(WITHOUT_READBACK) == 1
    selected = compile(dedent(WITHOUT_READBACK), "<graph-query-width>", "exec")
    prior = compile(dedent(ORIGINAL), "<prior-query-width>", "exec")

    class Offsets:
        def __init__(self, values, allowed):
            self.values = values
            self.allowed = allowed
            self.reads = 0

        def cpu(self):
            if not self.allowed:
                raise AssertionError("The graph branch must not synchronously read offsets")
            self.reads += 1
            return self

        def __getitem__(self, key):
            return Offsets(self.values[key], self.allowed)

        def __sub__(self, other):
            assert len(self.values) == len(other.values)
            return Offsets([x - y for x, y in zip(self.values, other.values)], self.allowed)

        def max(self):
            return SimpleNamespace(item=lambda: max(self.values))

    count = 0
    for graph, verify_mode, width, offsets in product((False, True), (False, True), (5, 9),
                                                     ([0], [0, 6], [0, 7, 11, 35], [0, 0, 8])):
        context = dict(self=SimpleNamespace(graph_mode=graph, _dsv4_graph_tokens_per_req=width),
                       fb=SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: verify_mode)),
                       bs=len(offsets) - 1)
        previous = dict(context, buf=SimpleNamespace(cu=Offsets(offsets, True)))
        current = dict(context, buf=SimpleNamespace(cu=Offsets(offsets, not graph)))
        exec(prior, previous)
        exec(selected, current)
        assert previous['max_q'] == current['max_q']
        assert previous['buf'].cu.reads == 1 and current['buf'].cu.reads == int(not graph)
        count += 1
    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    code = render(args.backend)
    cases = verify(code)
    args.output.write_text(code)
    print(json.dumps({'reference_backend_sha256': BACKEND, 'candidate_backend_sha256': sha256(code.encode()).hexdigest(),
                      'cases': cases, 'same_query_width': True, 'graph_offset_reads': 0,
                      'eager_offset_reads': 1}, indent=2))
