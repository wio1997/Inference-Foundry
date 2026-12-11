"""Verify the mapped replay-only tiling and graph fallback with CPU Torch."""

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import torch


class ProbeTensor:
    device = SimpleNamespace(type="npu")

    def __init__(self, tensor):
        self.tensor = tensor

    def size(self, dim):
        return self.tensor.size(dim)

    def new_empty(self, shape):
        return self.tensor.new_empty(shape)

    def __getitem__(self, key):
        return self.tensor[key]


def check(source):
    tree = ast.parse(source.read_bytes())
    hc = next(node for node in tree.body if getattr(node, "name", "") == "DeepseekV41HyperConnection")
    methods = [node for node in hc.body if getattr(node, "name", "") in ("hc_pre", "hc_pre_replay")]
    graph = False
    scope = {"torch": torch, "in_acl_graph": lambda: graph, "logger": SimpleNamespace(info=lambda *args: None)}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), scope)
    torch.set_num_threads(1)
    torch.manual_seed(1017)
    for rows, width, graph in ((0, 64, False), (5, 64, False), (512, 64, False), (513, 5120, False),
                               (1027, 5120, False), (1027, 5120, True)):
        x = torch.randn((rows, 4, width), dtype=torch.bfloat16)
        weights = torch.rand((rows, 4), dtype=torch.float32)
        calls = []

        def pre(value, mix):
            tensor = value.tensor if isinstance(value, ProbeTensor) else value
            calls.append(tensor.size(0))
            return scope["hc_pre"](None, tensor, mix)

        got = scope["hc_pre_replay"](SimpleNamespace(hc_pre=pre), ProbeTensor(x), weights)
        torch.testing.assert_close(got, scope["hc_pre"](None, x, weights), rtol=0, atol=0)
        assert sum(calls) == rows and max(calls) <= (rows if graph else 512)
        print(rows, width, graph, calls, "bitwise")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    check(parser.parse_args().source)
