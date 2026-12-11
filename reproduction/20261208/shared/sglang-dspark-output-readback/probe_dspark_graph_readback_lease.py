"""Read graph-owned DSpark-shaped outputs while successive replays reuse them."""

from hashlib import sha256
from importlib.metadata import version
import inspect
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from sglang.srt.utils.device import async_d2h


def event():
    return torch.npu.Event(enable_timing=True)


def exercise(graph, graph_outputs, graph_inputs, cases, forward, copy, work, early):
    left, right, out = work
    issued = []
    previous_copy = None
    torch.npu.synchronize()
    for case in cases:
        start, post_done, copy_done = (event() for _ in range(3))
        with torch.npu.stream(forward):
            if previous_copy is not None:
                forward.wait_event(previous_copy)
            start.record()
            for dest, source in zip(graph_inputs, case, strict=True):
                dest.copy_(source)
            graph.replay()

        def submit_readback():
            copy.wait_stream(forward)
            with torch.npu.stream(copy):
                host = tuple(async_d2h(value) for value in graph_outputs)
                copy_done.record()
            return host

        if early:
            host = submit_readback()
        with torch.npu.stream(forward):
            for _ in range(32):
                torch.mm(left, right, out=out)
            post_done.record()
        if not early:
            host = submit_readback()
        issued.append((host, start, post_done, copy_done))
        previous_copy = copy_done

    torch.npu.synchronize()
    return [(host, start.elapsed_time(post_done), start.elapsed_time(copy_done))
            for host, start, post_done, copy_done in issued]


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    forward = torch.npu.Stream()
    copy = torch.npu.Stream()
    host_cases = [
        (torch.arange(20, dtype=torch.int64).reshape(4, 5) + 1000 * i,
         torch.arange(4, dtype=torch.int32) + i,
         torch.full((4,), i % 4, dtype=torch.int32))
        for i in range(32)
    ]
    cases = [tuple(tensor.to("npu") for tensor in case) for case in host_cases]
    graph_inputs = tuple(value.clone() for value in cases[0])
    matrix = torch.full((1024, 1024), 0.25, device="npu", dtype=torch.bfloat16)
    work = matrix, torch.full_like(matrix, 0.5), torch.empty_like(matrix)
    forward.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(forward):
        for _ in range(3):
            tuple(tensor + 1 for tensor in graph_inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=forward):
        graph_outputs = tuple(tensor + 1 for tensor in graph_inputs)
    addresses = tuple(value.data_ptr() for value in graph_outputs)

    summaries = {}
    for name, early in (("after_post_verify", False), ("before_post_verify", True)):
        observed = exercise(graph, graph_outputs, graph_inputs, cases, forward, copy, work, early)
        assert tuple(value.data_ptr() for value in graph_outputs) == addresses
        timings = []
        for i, ((host, post_ms, copy_ms), original) in enumerate(zip(observed, host_cases, strict=True)):
            assert all(value.is_pinned() and torch.equal(value, expected + 1)
                       for value, expected in zip(host, original, strict=True)), (name, i)
            timings.append({"post_verify_done_ms": post_ms, "readback_done_ms": copy_ms})
        summaries[name] = {
            "validated_replays": len(observed),
            "readback_done_ms_median": median(sample["readback_done_ms"] for sample in timings),
            "readback_finished_before_post_verify": sum(
                sample["readback_done_ms"] < sample["post_verify_done_ms"] for sample in timings),
            "timings": timings,
        }
    copy_source = Path(inspect.getfile(async_d2h))
    print(json.dumps({
        "scope": "Single 910C device and synthetic ACLGraph output buffers. The following replay waits for completion of the preceding readback before rewriting static outputs.",
        "torch": version("torch"),
        "torch_npu": version("torch-npu"),
        "copy_primitive_sha256": sha256(copy_source.read_bytes()).hexdigest(),
        "constant_graph_output_addresses": True,
        "copied_bytes_per_replay": sum(t.numel() * t.element_size() for t in host_cases[0]),
        "host_sync_only_at_sequence_boundaries": True,
        "results": summaries,
    }, indent=2))


if __name__ == "__main__":
    main()
