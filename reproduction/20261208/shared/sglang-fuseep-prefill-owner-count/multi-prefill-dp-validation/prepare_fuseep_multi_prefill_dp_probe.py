"""Use the verified batch guard when the request wave has several Prefill DPs."""

import argparse
from hashlib import sha256
from pathlib import Path

MIXED_SHA = "d2d8869f70d48a202da22b4947b887e99b214475e36256647a4064f205828883"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unrecognized validated source at {old[:65]}")
    return text.replace(old,new,1)


def expanded_wrapper(s):
    if sha256(s.encode()).hexdigest()!=MIXED_SHA:
        raise ValueError("Expected the mixed-DP candidate used for the complete EP16 check")
    return replace(s,"or sum(rows > _DECODE_MAX_PADDED_ROWS for rows in dp_rows) != 1):",
                   "or not any(rows > _DECODE_MAX_PADDED_ROWS for rows in dp_rows)):")


def expanded_probe(s):
    start=s.index("DP_ROWS = (8192, 4, 8, 0)")
    stop=s.index("    ids, active = ids_cpu.to(device), active_cpu.to(device)",start)
    s=s[:start]+'''DP_CASES = ((8192, 8192, 0, 0), (8192, 8192, 8192, 8192))


def source_ids(rank, mode, dp_rows):
    dp = rank // 4
    active_rows = min(2048, dp_rows[dp])
    rows = torch.arange(max(1, active_rows), dtype=torch.int32)
    experts = torch.arange(TOPK, dtype=torch.int32)
    modulus = LOCAL_EXPERTS if mode == "single_owner" else EXPERTS
    ids = (13 * rows[:,None] + 3 * experts[None,:] + 17 * rank) % modulus
    active = rows < active_rows
    ids.masked_fill_(~active[:, None], 0)
    return ids, active


def evaluate(module, rank, device, group, comm, weights, mode, dp_rows):
    limit = module.prefill_receive_limit(dp_rows, True)
    expected = 98304 if dp_rows[2]==0 else 196608
    if limit != expected:
        raise ValueError(f"Unexpected multi-Prefill receive ceiling: {limit}, wanted {expected}")
    ids_cpu, active_cpu = source_ids(rank, mode, dp_rows)
''' + s[stop:]
    s=replace(s,"module.PrefillRouteCheck(DP_ROWS, rank // 4, device)",
                "module.PrefillRouteCheck(dp_rows, rank // 4, device)")
    s=replace(s,'''                if rank == 4 and layer == 1:
                    current_mask[4] = True
                if rank == 12 and layer == 2:
                    current_mask[0] = True''',
                '''                if dp_rows[3] == 0 and rank == 12 and layer == 2:
                    current_mask[0] = True''')
    s=replace(s,'''            if str(exc) != ("FuseEP Prefill batch has 2 invalid active expert routes "
                            "and 2 active rows beyond their padded DP source limits"):
''',
                '''            padded = 1 if dp_rows[3] == 0 else 0
            if str(exc) != ("FuseEP Prefill batch has 2 invalid active expert routes "
                            f"and {padded} active rows beyond their padded DP source limits"):
''')
    s=replace(s,'    return {\n        "distribution": mode, "layers_per_batch": LAYERS, "dp_rows": DP_ROWS,',
                '''    peaks = {}
    for arm in (0, 1):
        dist.barrier()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        resident = torch.npu.memory_allocated()
        forward(arm)
        torch.npu.synchronize()
        peaks["per_layer" if arm==0 else "per_batch"] = torch.npu.max_memory_allocated() - resident
    return {
        "distribution": mode, "layers_per_batch": LAYERS, "dp_rows": dp_rows,
        "torch_peak_delta_bytes": peaks,''')
    s=replace(s,'''            cases = [evaluate(module, rank, device, world, comm, weights, dist_case)
                     for dist_case in ("spread", "single_owner")]''',
                '''            cases = [evaluate(module, rank, device, world, comm, weights, dist_case, dp)
                     for dp in DP_CASES for dist_case in ("spread", "single_owner")]''')
    return s


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("mixed_wrapper","mixed_probe","output"):
        cli.add_argument(arg,type=Path)
    a=cli.parse_args()
    for n,s in (("fuseep_dsv41.py",expanded_wrapper(a.mixed_wrapper.read_text())),
                ("probe_fuseep_batch_validation.py",expanded_probe(a.mixed_probe.read_text()))):
        compile(s,n,"exec")
        (a.output/n).write_text(s)
        print(n,sha256((a.output/n).read_bytes()).hexdigest())
