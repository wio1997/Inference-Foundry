"""Split the owner-count wait on the caller NPU stream with sampled events."""

import argparse
import json
from pathlib import Path
from statistics import median

import stage_fuseep_batch_validation_formal as common
import stage_fuseep_owner_arrivals as arrivals


SAMPLE_LAYERS = (1, 5, 10, 15, 19)


def bind(wrapper, model):
    wrapper, model = arrivals.bind(wrapper, model)
    edit = arrivals.edit
    wrapper = edit(
        wrapper,
        '    if ordinal not in (2, 3, 5, 8, 12, 16):',
        f'    if ordinal not in (2, 5, 12) or layer_id not in {SAMPLE_LAYERS!r}:',
    )
    wrapper = edit(
        wrapper,
        'def _exact_owner_capacity(ids, active, group, global_limit, dist, layer_id=None, global_tokens=None):',
        '''_owner_device_events = {}


def _exact_owner_capacity(ids, active, group, global_limit, dist, layer_id=None, global_tokens=None):''',
    )
    wrapper = edit(
        wrapper,
        '''    started = monotonic_ns() if sample is not None else 0
    counts = owner_counts(ids.contiguous(), active.contiguous())
    communicator = histogram_group(group)
    arrived = monotonic_ns() if sample is not None else 0
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=communicator)
    enqueued = monotonic_ns() if sample is not None else 0''',
        '''    events = None
    if sample is not None:
        import torch_npu
        events = _owner_device_events.get(ids.device)
        if events is None:
            events = tuple(torch.npu.Event(enable_timing=True) for _ in range(4))
            _owner_device_events[ids.device] = events
        events[0].record()
    started = monotonic_ns() if sample is not None else 0
    counts = owner_counts(ids.contiguous(), active.contiguous())
    communicator = histogram_group(group)
    if events is not None:
        events[1].record()
    arrived = monotonic_ns() if sample is not None else 0
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=communicator)
    enqueued = monotonic_ns() if sample is not None else 0
    if events is not None:
        events[2].record()''',
    )
    wrapper = edit(
        wrapper,
        '''    received = int(torch.where(invalid > 0, -invalid, maximum).item())
    if sample is not None:
        ended = monotonic_ns()''',
        '''    result = torch.where(invalid > 0, -invalid, maximum)
    if events is not None:
        events[3].record()
    received = int(result.item())
    if sample is not None:
        ended = monotonic_ns()
        device_ms = [a.elapsed_time(b) for a, b in zip(events, events[1:])]''',
    )
    wrapper = edit(
        wrapper,
        '''            "readback_end_ns":ended, "source_rows":ids.shape[0], "exact_receive":received,''',
        '''            "readback_end_ns":ended, "source_rows":ids.shape[0], "exact_receive":received,
            "caller_stream_device_ms":device_ms,''',
    )
    return wrapper, model


def collect(source):
    result = arrivals.summaries(source)
    result["scope"] = (
        "Eager owner-count samples on all 16 ranks. Device events bound the caller stream "
        "around local owner counting, the collective dependency and scalar preparation. "
        "They do not measure the HCCL kernel in isolation or the host scalar copy."
    )
    for key, cohort in result["cohorts"].items():
        rows = [group for group in result["matches"] if sum(x > 128 for x in group["dp_rows"]) == int(key)]
        names = ("local_count", "collective_dependency", "scalar_preparation")
        for index, name in enumerate(names):
            maxima = [max(rank["caller_stream_device_ms"][index] for rank in group["ranks"]) for group in rows]
            if any(value < 0 for value in maxima):
                raise ValueError("Nonmonotonic NPU stream event interval")
            cohort[f"max_rank_{name}_ms"] = {"median": median(maxima), "maximum": max(maxima)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "collect"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        common.bind = bind
        common.stage(args.source.resolve(strict=True), args.target.resolve(strict=True))
        (args.target / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    else:
        args.target.write_text(json.dumps(collect(args.source), indent=2) + "\n")
