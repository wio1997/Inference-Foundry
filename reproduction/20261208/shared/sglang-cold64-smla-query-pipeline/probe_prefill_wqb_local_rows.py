"""Measure WQ_B at the current head partition and proposed query partition."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
from safetensors import safe_open


ROWS = 8192
INPUT = 1280
GROUPS = 4
BAND = 8192
PREFIX = "layers.{}.attn.wq_b.{}"


def load_projection(root, index, layer):
    tensors = {}
    for name in ("weight", "weight_scale", "weight_offset"):
        key = PREFIX.format(layer, name)
        with safe_open(root / index[key], framework="pt", device="cpu") as file:
            tensors[name] = file.get_tensor(key)
    weight, scales, offset = (tensors[name] for name in ("weight", "weight_scale", "weight_offset"))
    assert tuple(weight.shape) == (GROUPS * BAND, INPUT) and weight.dtype == torch.int8
    assert tuple(scales.shape) == tuple(offset.shape) == (GROUPS * BAND, 1)
    assert (scales > 0).all().item() and torch.isfinite(scales).all().item()
    assert not torch.count_nonzero(offset).item(), "The symmetric WQ_B fixture requires zero checkpoint offsets."
    return weight, scales.flatten().to(torch.bfloat16)


def pack(weight, scales):
    nz = torch_npu.npu_format_cast(weight.T.contiguous().npu(), 29)
    assert torch_npu.get_npu_format(nz) == 29
    return nz, scales.contiguous().npu()


def project(inputs, parameters):
    weight, weight_scale = parameters
    quantized, token_scale = torch_npu.npu_dynamic_quant(inputs)
    return torch_npu.npu_quant_matmul(quantized, weight, weight_scale, pertoken_scale=token_scale,
                                     output_dtype=torch.bfloat16)


def timings(inputs, parameters, runs):
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(runs)]
    for start, end in events:
        start.record()
        project(inputs, parameters)
        end.record()
    events[-1][1].synchronize()
    return [start.elapsed_time(end) for start, end in events]


def verify(inputs, bands, params):
    references = [project(inputs, parameters) for parameters in bands]
    checks = []
    width = ROWS // GROUPS
    for start in range(0, ROWS, width):
        full = project(inputs[start:start + width], params)
        for band, expected in enumerate(references):
            actual = full[:, band * BAND:(band + 1) * BAND]
            ref = expected[start:start + width]
            equal = torch.equal(actual, ref)
            checks.append({"bitwise_equal": equal,
                           "max_abs_error": 0.0 if equal else (actual.float() - ref.float()).abs().max().item()})
    return checks


def examine(root, index, layer, inputs):
    weight, scales = load_projection(root, index, layer)
    params = pack(weight, scales)
    bands = [pack(weight[begin:begin + BAND], scales[begin:begin + BAND]) for begin in range(0, GROUPS * BAND, BAND)]
    checks = verify(inputs, bands, params) + verify(-inputs, bands, params)
    # Match each output band with the corresponding receiver slice. All
    # four variants run the same operator and are retained independently.
    samples = []
    for band, parameters in enumerate(bands):
        rows = inputs[band * (ROWS // GROUPS):(band + 1) * (ROWS // GROUPS)]
        timings(inputs, parameters, 3)
        timings(rows, params, 3)
        current = timings(inputs, parameters, 8)
        candidate = timings(rows, params, 16)
        current += timings(inputs, parameters, 8)
        samples.append({"band": band, "current_ms": current, "local_rows_ms": candidate,
                        "median_ms": {"current": median(current), "local_rows": median(candidate)}})
    return {"layer": layer, "weight_sha256": sha256(weight.numpy().tobytes()).hexdigest(),
            "checkpoint_weight_shape": list(weight.shape), "weight_offset_nonzero": 0,
            "parity": checks, "samples": samples}


def run(root, layers):
    raw = (root / "quant_model_weights.safetensors.index.json").read_bytes()
    index = json.loads(raw)["weight_map"]
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    rng = torch.Generator().manual_seed(888922)
    inputs = torch.randn((ROWS, INPUT), dtype=torch.bfloat16, generator=rng).npu()
    return {"scope": "Actual W8A8 checkpoint weights with deterministic BF16 query-projection input. Dynamic quantization and matmul only.",
            "checkpoint_index_sha256": sha256(raw).hexdigest(), "torch": torch.__version__, "torch_npu": torch_npu.__version__,
            "current_shape": [ROWS, INPUT, BAND], "local_rows_shape": [ROWS // GROUPS, INPUT, GROUPS * BAND],
            "layers": [examine(root, index, layer, inputs) for layer in layers]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=(0, 1, 19))
    options = parser.parse_args()
    with torch.inference_mode():
        print(json.dumps(run(options.model, options.layers), indent=2, allow_nan=False))
