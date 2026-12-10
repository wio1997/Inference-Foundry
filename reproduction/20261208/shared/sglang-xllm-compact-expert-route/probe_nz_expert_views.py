"""Check whether packed NPU expert slices preserve NZ format and storage."""

import json


FRACTAL_NZ = 29
ND = 2
SHAPES = {"gate_up": (5120, 4608), "down": (2304, 5120)}


def inspect_tensor(torch, torch_npu, name, shape):
    source = torch.zeros((3, *shape), dtype=torch.int8, device="npu:0")
    for expert in range(source.shape[0]):
        for row in (0, 15, 16, shape[0] - 1):
            for column in (0, 31, 32, shape[1] - 1):
                source[expert, row, column] = (expert * 49 + row + column) % 127 - 63
    packed = torch_npu.npu_format_cast(source, FRACTAL_NZ)
    assert torch_npu.get_npu_format(packed) == FRACTAL_NZ
    assert torch.equal(torch_npu.npu_format_cast(packed, ND), source)
    owner = packed.untyped_storage()
    results = []
    for slot in (0, 1, 2):
        for method in ("select", "narrow-squeeze"):
            try:
                view = packed.select(0, slot) if method == "select" else packed.narrow(0, slot, 1).squeeze(0)
                fmt = torch_npu.get_npu_format(view)
                same_storage = view.untyped_storage().data_ptr() == owner.data_ptr()
                same_data = torch.equal(torch_npu.npu_format_cast(view, ND), source[slot])
                results.append({
                    "slot": slot,
                    "method": method,
                    "format": fmt,
                    "same_storage": same_storage,
                    "offset": view.storage_offset(),
                    "expected_packed_offset": slot * shape[0] * shape[1],
                    "same_logical_values": same_data,
                })
            except (RuntimeError, ValueError) as error:
                results.append({"slot": slot, "method": method, "error_type": type(error).__name__})
    torch.npu.synchronize()
    return {"weight": name, "shape": list(shape), "packed_storage_bytes": owner.nbytes(), "slices": results}


def main():
    import torch
    import torch_npu

    torch_npu.npu.config.allow_internal_format = True
    torch.npu.set_device("npu:0")
    rows = [inspect_tensor(torch, torch_npu, role, shape) for role, shape in SHAPES.items()]
    print(json.dumps({
        "scope": "TorchNPU handle and values only. Does not exercise ACLNN tensor-list consumption.",
        "torch_npu": torch_npu.__version__,
        "weights": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
