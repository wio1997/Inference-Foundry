"""Check positions, KV locations, verify IDs and inverse indices on a real 910C."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch_npu

from prepare_ascend_ragged_window import NATIVE_PATH, NATIVE_SHA, render


CASES = (
    ((1,), 5), ((5,), 5), ((1, 4), 10), ((3, 5), 10),
    ((1, 2, 4), 10), ((5, 4, 2), 15), ((1, 2, 1, 3), 10), ((5, 4, 3, 2), 20),
)


def load(path, module_name):
    spec = spec_from_file_location(module_name, path)
    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def fixture(lengths, rows):
    width, stride = 5, 257
    batch_size = len(lengths)
    prefixes = [51 + i * 13 for i in range(batch_size)]
    pool = [6 - 2 * i for i in range(batch_size)]
    device = "npu"
    req_to_token = torch.arange(7 * stride, dtype=torch.int32, device=device).view(7, stride)
    anchors = torch.arange(batch_size * width, dtype=torch.int64, device=device).view(batch_size, width) + 1000
    drafts = torch.arange(batch_size * (width - 1), dtype=torch.int64, device=device).view(batch_size, width - 1) + 2000
    ns = SimpleNamespace
    opts = {"batch": ns(seq_lens=torch.tensor(prefixes, dtype=torch.int64, device=device),
                        req_pool_indices=torch.tensor(pool, dtype=torch.int64, device=device)),
            "layout": ns(verify_lens=torch.tensor(lengths, dtype=torch.int32, device=device), graph_num_tokens=rows),
            "draft_block_ids": anchors, "draft_tokens": drafts, "bs": batch_size, "device": device,
            "verify_num_draft_tokens": width, "model_runner": ns(req_to_token_pool=ns(req_to_token=req_to_token))}
    wanted = {k: [] for k in ("positions", "verify_cache_loc", "verify_ids", "window_index")}
    for i, length in enumerate(lengths):
        for lane in range(length):
            position = prefixes[i] + lane
            wanted["positions"].append(position)
            wanted["verify_cache_loc"].append(pool[i] * stride + position)
            wanted["verify_ids"].append(1000 + i * width if lane == 0 else 2000 + i * (width - 1) + lane - 1)
            wanted["window_index"].append(i * width + lane)
    for key, array in wanted.items():
        array.extend([-1 if key == "window_index" else 0] * (rows - len(array)))
    return opts, wanted


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    original_path = Path(NATIVE_PATH)
    source = original_path.read_bytes()
    repaired = Path("/test/dspark_verify_window_repaired.py")
    repaired.write_text(render(source))
    original = load(original_path, "task18_window_original")
    candidate = load(repaired, "task18_window_repaired")

    args, expected = fixture(*CASES[0])
    try:
        out = original.build_ragged_verify_window_triton(**args)
        assert all(getattr(out, name).cpu().tolist() == values for name, values in expected.items())
        baseline = "original_compiled_for_component_case"
    except Exception as exc:
        if "operand type mismatch" not in str(exc) or "xi1" not in str(exc) or "xi8" not in str(exc):
            raise
        baseline = "original_reproduced_i1_i8_buffer_mismatch"

    results = []
    for lengths, rows in CASES:
        args, expected = fixture(lengths, rows)
        actual = candidate.build_ragged_verify_window_triton(**args)
        assert all(getattr(actual, name).dtype == torch.int64 and getattr(actual, name).cpu().tolist() == value
                   for name, value in expected.items()), (lengths, rows)
        results.append({"verify_lengths": lengths, "graph_rows": rows, "exact_fields": 4})
    print(json.dumps({"scope": "Single-card ragged verify window compiler and tensor-value test. End-to-end compact graphs are separate.",
                      "native_sha256": NATIVE_SHA, "repaired_sha256": sha256(repaired.read_bytes()).hexdigest(),
                      "original_result": baseline, "cases": results}, indent=2))


if __name__ == "__main__":
    main()
