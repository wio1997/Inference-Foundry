"""Compare two DSpark readback boundaries with the installed SGLang copy primitive."""

import hashlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path
from statistics import median
import time

import torch
import torch_npu

from sglang.srt.utils.device import async_d2h


def timed_event():
    return torch.npu.Event(enable_timing=True)


def trial(copy_before_post_verify, op_count, forward, copy, inputs, matrices):
    start, accepted, post_verify_done, copy_done = (timed_event() for _ in range(4))
    torch.npu.synchronize()
    with torch.npu.stream(forward):
        start.record()
        outputs = tuple(tensor + 1 for tensor in inputs)
        accepted.record()

    def submit_readback():
        copy.wait_stream(forward)
        with torch.npu.stream(copy):
            cpu = tuple(async_d2h(tensor) for tensor in outputs)
            copy_done.record()
        return cpu

    if copy_before_post_verify:
        host = submit_readback()

    left, right, out = matrices
    with torch.npu.stream(forward):
        for _ in range(op_count):
            torch.mm(left, right, out=out)
        post_verify_done.record()

    if not copy_before_post_verify:
        host = submit_readback()

    queried_at = time.monotonic_ns()
    ready_at_host_return = bool(copy_done.query())
    query_ns = time.monotonic_ns() - queried_at
    post_verify_done.synchronize()
    copy_done.synchronize()
    assert all(buffer.is_pinned() for buffer in host)
    return host, {
        "verify_marker_ms": start.elapsed_time(accepted),
        "post_verify_done_ms": start.elapsed_time(post_verify_done),
        "copy_done_ms": start.elapsed_time(copy_done),
        "host_query_ns": query_ns,
        "ready_at_host_return": ready_at_host_return,
    }


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    forward = torch.npu.Stream()
    copy = torch.npu.Stream()
    cpu_inputs = (
        torch.arange(20, dtype=torch.int64).reshape(4, 5),
        torch.arange(4, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
    )
    inputs = tuple(tensor.to("npu") for tensor in cpu_inputs)
    expected = tuple(tensor + 1 for tensor in cpu_inputs)
    left = torch.full((1024, 1024), 0.25, device="npu", dtype=torch.bfloat16)
    right = torch.full_like(left, 0.5)
    out = torch.empty_like(left)
    matrices = left, right, out
    for early in (False, True):
        trial(early, 16, forward, copy, inputs, matrices)

    scenarios = []
    for op_count in (0, 32, 128):
        trials = []
        for pair in range(8):
            arms = {}
            for early in (False, True) if pair % 2 == 0 else (True, False):
                host, timings = trial(early, op_count, forward, copy, inputs, matrices)
                assert all(torch.equal(actual, wanted) for actual, wanted in zip(host, expected))
                arms["early" if early else "late"] = timings
            trials.append(arms)
        scenarios.append({
            "post_verify_bf16_matmuls": op_count,
            "paired_trials": len(trials),
            "early_arm_copy_done_ms_median": median(t["early"]["copy_done_ms"] for t in trials),
            "late_arm_copy_done_ms_median": median(t["late"]["copy_done_ms"] for t in trials),
            "copy_done_advance_ms_median": median(t["late"]["copy_done_ms"] - t["early"]["copy_done_ms"]
                                                  for t in trials),
            "early_copy_before_post_verify_done": sum(t["early"]["copy_done_ms"] < t["early"]["post_verify_done_ms"]
                                                      for t in trials),
            "late_copy_before_post_verify_done": sum(t["late"]["copy_done_ms"] < t["late"]["post_verify_done_ms"]
                                                     for t in trials),
            "trials": trials,
        })
    source = Path(inspect.getfile(async_d2h))
    print(json.dumps({
        "scope": "One 910C logical device. Synthetic BF16 workload and three fixed result tensors. No graph-owned buffer reuse or end-to-end scoring.",
        "torch": version("torch"),
        "torch_npu": version("torch-npu"),
        "copy_primitive_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "copied_bytes": sum(tensor.numel() * tensor.element_size() for tensor in cpu_inputs),
        "all_value_checks_pass": True,
        "scenarios": scenarios,
    }, indent=2))


if __name__ == "__main__":
    main()
