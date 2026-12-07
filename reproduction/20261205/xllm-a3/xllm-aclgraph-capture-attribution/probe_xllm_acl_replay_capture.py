"""Run an eager or graph workload under xLLM's own ACL profiling activities."""

import argparse
import ctypes
from pathlib import Path

import torch
import torch_npu


def run(output, mode, expected_devices):
    hooks = ctypes.CDLL(str(Path("acl_profile_hooks.so").resolve()))
    hooks.probe_profile_begin.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p))
    hooks.probe_profile_end.argtypes = (ctypes.c_void_p,)
    torch.npu.set_device(0)
    assert torch_npu.npu.device_count() == expected_devices
    value = torch.ones((64, 512), dtype=torch.bfloat16, device="npu")
    weight = torch.ones((512, 512), dtype=torch.bfloat16, device="npu")

    def forward():
        return torch.relu(value @ weight)

    if mode == "graph":
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            forward()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = forward()
        torch.npu.current_stream().wait_stream(stream)
        work = graph.replay
    else:
        result = forward()
        work = forward

    torch.npu.synchronize()
    output.mkdir()
    config = ctypes.c_void_p()
    status = hooks.probe_profile_begin(bytes(output), ctypes.byref(config))
    if status != 0:
        raise RuntimeError(f"Unable to start ACL profiling: {status}")
    try:
        for _ in range(8):
            work()
        torch.npu.synchronize()
    finally:
        status = hooks.probe_profile_end(config)
        if status != 0:
            raise RuntimeError(f"Unable to stop ACL profiling: {status}")
    assert torch.all(result.cpu() == 512).item()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("mode", choices=("eager", "graph"))
    cli.add_argument("--expected-devices", type=int, required=True)
    args = cli.parse_args()
    with torch.inference_mode():
        run(args.output, args.mode, args.expected_devices)
