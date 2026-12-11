"""Compare two-wave ownership counts with the existing two-call implementation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from fuseep_owner_counts import owner_counts
from fuseep_owner_counts_two_waves import two_wave_owner_counts


def timed(call, device, repeats=32):
    start, finish = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        call()
    finish.record()
    finish.synchronize()
    return start.elapsed_time(finish) / repeats


def verify(device):
    rng = torch.Generator().manual_seed(10837)
    cases = []
    for rows in (0, 1, 32, 1024, 2048, 2049, 2560, 3072):
        ids = torch.randint(-35, 430, (rows,6), dtype=torch.int32, generator=rng).to(device)
        mask = (torch.rand(rows,generator=rng) > .2).to(device)

        def old():
            return torch.stack((owner_counts(ids[:2048],mask[:2048]),owner_counts(ids[2048:],mask[2048:])))

        def new():
            return two_wave_owner_counts(ids,mask)

        expected = old()
        observed = new()
        assert expected.shape == observed.shape == (2,17) and torch.equal(expected,observed)
        kept = (observed[:, :-1].sum(1)+observed[:, -1]).cpu().tolist()
        assert kept == [int(mask[:2048].sum())*6,int(mask[2048:].sum())*6]
        timings = {"two_existing_calls": [], "combined": []}
        arms = {"two_existing_calls":old,"combined":new}
        for turn in range(8):
            for name in tuple(arms)[::(-1 if turn % 2 else 1)]:
                timings[name].append(timed(arms[name],device))
        cases.append({"rows":rows,"outputs_equal":True,"active_routes_by_wave":kept,
                      "invalid_counts":observed[:, -1].cpu().tolist(),"samples_ms":timings,
                      "median_ms":{name:median(arm) for name,arm in timings.items()}})
    return cases


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    assert torch.npu.device_count()==1
    torch.npu.set_device(0)
    torch.npu.init()
    torch.set_num_threads(1)
    src=Path(__file__).resolve().parent/'fuseep_owner_counts.py'
    digest=sha256(src.read_bytes()).hexdigest()
    assert digest=='38958d7e808aeb14883a7b28026c0743f5866cff8f244293a82efec208940484'
    with torch.inference_mode():
        result=verify(torch.device("npu",0))
    args.output.write_text(json.dumps({"scope":"One A3 logical device, production route counter and deterministic fixtures.",
                                       "production_counter_sha256":digest,"torch_npu":torch_npu.__version__,
                                       "cases":result},indent=2,allow_nan=False)+'\n')
