#!/usr/bin/env python3
"""Exercise the staged scheduler readiness collector with one real NPU event."""

import argparse
from collections import deque
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
from types import SimpleNamespace

import torch
import torch_npu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collector")
    args = parser.parse_args()
    spec = spec_from_file_location("task18_collector", args.collector)
    collector = module_from_spec(spec)
    spec.loader.exec_module(collector)

    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    stream = torch.npu.Stream()
    event = torch.npu.Event()
    result = SimpleNamespace(copy_done=event)
    scheduler = SimpleNamespace(result_queue=deque([(None, result)]))
    entry = SimpleNamespace(inflight={id(result): (result, None, 0, {"mode": "decode"})})
    registry = SimpleNamespace(active=(entry,))
    unrecorded = collector.probe_previous_decode_copy(scheduler, registry)
    assert unrecorded[-1] == "unrecorded"
    with torch.npu.stream(stream):
        tensor = torch.ones(32, device="npu")
        for _ in range(24):
            tensor = tensor + 1
        event.record(stream)
    recorded = collector.probe_previous_decode_copy(scheduler, registry)
    assert bool(event.npu_event) and recorded[-1] in {"ready", "pending"}, recorded[-1]
    event.synchronize()
    complete = collector.probe_previous_decode_copy(scheduler, registry)
    assert complete[-1] == "ready" and tensor.cpu()[0].item() == 25
    print(json.dumps({
        "torch": version("torch"),
        "torch_npu": version("torch-npu"),
        "device_count": torch.npu.device_count(),
        "unrecorded_status": unrecorded[-1],
        "recorded_status": recorded[-1],
        "synchronized_status": complete[-1],
        "recorded_query_ns": recorded[2] - recorded[1],
        "synchronized_query_ns": complete[2] - complete[1],
    }))


if __name__ == "__main__":
    main()
