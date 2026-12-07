# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.
"""Exercise the public QLI V3 wrapper against the native Torch schema on CPU."""

import argparse
import ast
import inspect
import json
from pathlib import Path
import re
import runpy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


def _operator_signature(native: Path) -> inspect.Signature:
    for definition in re.finditer(r'\bm\.def\(\s*((?:"[^"\n]*"\s*)+)\);', native.read_text()):
        schema = "".join(ast.literal_eval(value) for value in re.findall(r'"[^"\n]*"', definition[1]))
        if schema.startswith("quant_lightning_indexer_v3("):
            parameters = schema.partition("(")[2].partition(")")[0].split(", ")
            return inspect.Signature([
                inspect.Parameter(parameter.rsplit(" ", 1)[1], inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for parameter in parameters
            ])
    raise ValueError("QLI V3 Torch schema is missing")


def _check(source: Path) -> dict[str, object]:
    kernel = source / "xllm-kernel"
    native = kernel / "csrc/npu/deepseek_v41_quant_indexer.cpp"
    wrapper = kernel / "python/xllm_kernel/ops/attention/dsv41/indexer/__init__.py"
    signature = _operator_signature(native)
    registered_types = ModuleType("xllm_kernel.ops.attention.dsv41")
    outputs = (object(), object(), object())
    calls = []

    def accept_native_arguments(*arguments: object) -> tuple[object, object, object]:
        calls.append(signature.bind(*arguments).arguments)
        return outputs

    registered_types._INDEXER = object()
    registered_types._INDEXER_METADATA = object()
    registered_types._SPARSE_INDEXER_METADATA = object()
    registered_types._INDEXER_V3 = SimpleNamespace(
        get_prepared=lambda: SimpleNamespace(function=accept_native_arguments),
    )
    with patch.dict(sys.modules, {registered_types.__name__: registered_types}):
        entry = runpy.run_path(str(wrapper))["quant_lightning_indexer_v3"]

    test_results = []
    for mode, blocks, counts in ((1, None, None), (2, object(), object())):
        inputs = {name: object() for name in signature.parameters}
        inputs.update(candidate_mode=mode, candidate_blocks=blocks, candidate_lengths=counts,
                      residual_lengths=None, topk=512, max_query_len=5, compression_ratio=2,
                      candidate_count=64, candidate_block_size=8)
        try:
            returned = entry(**inputs)
        except TypeError as error:
            test_results.append({"candidate_mode": mode, "passed": False, "error": str(error)})
            continue
        assert returned is outputs
        forwarded = calls[-1]
        assert list(forwarded) == list(inputs)
        assert all(forwarded[name] is value for name, value in inputs.items())
        test_results.append({"candidate_mode": mode, "passed": True,
                             "candidate_lengths_forwarded": True})

    return {"native_argument_count": len(signature.parameters), "cases": test_results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    result = _check(parser.parse_args().source)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if all(case["passed"] for case in result["cases"]) else 1)
