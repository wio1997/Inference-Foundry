"""Compare ordinary FP32 weight loading with bounded device staging."""
import json
from hashlib import sha256
from pathlib import Path

import torch
import torch_npu

from deepinfer import _C
from deepinfer.hugging_face import weights


assert hasattr(_C, "engine")
torch.npu.set_device(0)
device = torch.device("npu:0")
assert device.type == "npu"
rows, width = 6601, 5120
source = torch.linspace(-4, 4, rows * width, dtype=torch.float32, device="cpu").reshape(rows, width)

reference = torch.empty(source.shape, dtype=torch.bfloat16, device=device)
actual = torch.empty_like(reference)


def measure(copy):
    torch.npu.synchronize()
    torch.npu.empty_cache()
    before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    copy()
    torch.npu.synchronize()
    return torch.npu.max_memory_allocated() - before


reference_peak = measure(lambda: reference.copy_(source.to(device=device)))
chunked_peak = measure(lambda: weights._copy_weight_in_rows(actual, source))
assert torch.equal(actual.cpu().view(torch.int16), reference.cpu().view(torch.int16))
assert 0 < chunked_peak < reference_peak
result = {
    "weights_sha256": sha256(Path(weights.__file__).read_bytes()).hexdigest(),
    "torch": torch.__version__,
    "torch_npu": torch_npu.__version__,
    "device_type": device.type,
    "shape": [rows, width],
    "source_dtype": str(source.dtype),
    "destination_dtype": str(actual.dtype),
    "bitwise_equal": True,
    "reference_peak_extra_bytes": reference_peak,
    "chunked_peak_extra_bytes": chunked_peak,
}
Path("chunked-weight-device.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, sort_keys=True))
