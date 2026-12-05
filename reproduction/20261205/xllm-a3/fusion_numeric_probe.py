"""Capture the first nonempty numerical comparison for each enabled fusion path."""

import json
import os
from pathlib import Path
from threading import Lock

import torch
import torch.distributed as dist


_lock = Lock()
_completed = set()


def verify_once(component, actual, reference):
    if component in _completed or any(tensor.numel() == 0 for tensor in actual):
        return
    with _lock:
        if component in _completed:
            return
        expected = reference()
        equal = len(actual) == len(expected) and all(
            a.dtype == b.dtype and a.shape == b.shape and a.device == b.device and torch.equal(a, b)
            for a, b in zip(actual, expected)
        )
        rank = dist.get_rank()
        destination = Path(os.environ['SGLANG_NPU_FUSION_PROBE_DIR'])
        destination.mkdir(parents=True, exist_ok=True)
        record = {'component': component, 'rank': rank, 'equal': equal,
                  'shapes': [list(tensor.shape) for tensor in actual],
                  'dtypes': [str(tensor.dtype) for tensor in actual]}
        with (destination / f'{component}-rank{rank}.json').open('x') as stream:
            print(json.dumps(record), file=stream)
        if not equal:
            raise ValueError(f'Fusion numerical comparison failed for {component} on rank {rank}')
        _completed.add(component)
