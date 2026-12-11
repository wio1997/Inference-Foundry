"""Compare ND and NZ weight layout at the measured 8192-row BF16 shapes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as functional
import torch_npu
from safetensors import safe_open


ROWS = 8192
OPERATORS = {
    "wqkv_a": (("layers.0.attn.wq_a.weight", "layers.0.attn.wkv.weight"), (1792, 5120)),
    "wo_b": (("layers.0.attn.wo_b.weight",), (5120, 2048)),
    "engram_wkv": (("layers.1.engram.wkv.weight",), (25600, 6144)),
}


def weights(root, index, label, keys, shape):
    parts = []
    for key in keys:
        with safe_open(root / index[key], framework="pt", device="cpu") as file:
            if label == "wo_b":
                source = file.get_slice(key)
                assert source.get_shape() == [5120, 8192]
                parts.append(source[:, :shape[1]])
            else:
                parts.append(file.get_tensor(key))
    result = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    assert result.dtype == torch.bfloat16 and tuple(result.shape) == shape
    return result.contiguous()


def timing(inputs, weight, count):
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(count)]
    for start, end in events:
        start.record()
        functional.linear(inputs, weight)
        end.record()
    events[-1][1].synchronize()
    return [start.elapsed_time(end) for start, end in events]


def compare(root, index, label, keys, shape):
    torch.manual_seed(37375)
    cpu_weight = weights(root, index, label, keys, shape)
    weight_hash = sha256(cpu_weight.view(torch.uint8).numpy().tobytes()).hexdigest()
    nd = cpu_weight.npu()
    inputs = torch.randn(ROWS, shape[1], dtype=torch.bfloat16).npu()
    record = {"operator": label, "checkpoint_weights": list(keys), "weight_sha256": weight_hash,
              "input_shape": list(inputs.shape), "weight_shape": list(shape), "nd_format": torch_npu.get_npu_format(nd)}
    reference = functional.linear(inputs, nd)
    torch.npu.synchronize()
    try:
        nz = torch_npu.npu_format_cast(nd, 29)
        record["nz_format"] = torch_npu.get_npu_format(nz)
        record["weight_values_identical"] = torch.equal(nd, torch_npu.npu_format_cast(nz, 2))
        candidate = functional.linear(inputs, nz)
        torch.npu.synchronize()
    except RuntimeError as error:
        record["candidate_error"] = str(error).splitlines()[0][:240]
        return record
    record["output_values_identical"] = torch.equal(reference, candidate)
    if not record["output_values_identical"]:
        record["sampled_max_abs_error"] = float(
            (reference[::128].float() - candidate[::128].float()).abs().max().item()
        )
    del reference, candidate
    for weight in (nd, nz):
        timing(inputs, weight, 4)
    samples = {"nd": [], "nz": []}
    for name, weight in (("nd", nd), ("nz", nz), ("nz", nz), ("nd", nd)) * 2:
        samples[name].extend(timing(inputs, weight, 8))
    record["median_ms"] = {name: median(value) for name, value in samples.items()}
    record["samples_ms"] = samples
    return record


def audit(root):
    version = (root / "quant_model_weights.safetensors.index.json").read_bytes()
    index = json.loads(version)["weight_map"]
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    with torch.inference_mode():
        records = [compare(root, index, label, keys, shape) for label, (keys, shape) in OPERATORS.items()]
    return {"scope": "Real checkpoint weights at the measured production projection shapes, with deterministic synthetic activations.",
            "checkpoint_index_sha256": sha256(version).hexdigest(), "torch": torch.__version__,
            "torch_npu": torch_npu.__version__, "rows": ROWS, "operators": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    print(json.dumps(audit(parser.parse_args().model), indent=2, allow_nan=False))
