"""Use the established four-layer EP16 probe with two Decode DPs active."""

import argparse
from pathlib import Path


def prepare(source):
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Probe source differs at {old[:72]}")
        source = source.replace(old, new, 1)

    replace("from probe_fuseep_bounded_prefill import BOUND, EP, EXPERTS, source_ids",
            "from probe_fuseep_bounded_prefill import EP, EXPERTS, TOPK")
    replace("LAYERS = 4\n\n\ndef evaluate", '''LAYERS = 4
DP_ROWS = (8192, 4, 8, 0)
ACTUAL_ROWS = (2048, 8, 8, 1)


def source_ids(rank, mode):
    dp = rank // 4
    rows = torch.arange(ACTUAL_ROWS[dp], dtype=torch.int32)
    experts = torch.arange(TOPK, dtype=torch.int32)
    modulus = LOCAL_EXPERTS if mode == "single_owner" else EXPERTS
    ids = (13 * rows[:,None] + 3 * experts[None,:] + 17 * rank) % modulus
    active = rows < min(DP_ROWS[dp], ACTUAL_ROWS[dp])
    ids.masked_fill_(~active[:, None], 0)
    return ids, active


def evaluate''')
    replace("    ids_cpu, active_cpu = source_ids(rank, mode)", '''    limit = module.prefill_receive_limit(DP_ROWS, True)
    if limit != 49440:
        raise ValueError(f"Unexpected mixed-DP sender ceiling: {limit}")
    ids_cpu, active_cpu = source_ids(rank, mode)''')
    replace("module.PrefillRouteCheck((8192, 0, 0, 0), rank // 4, device)",
            "module.PrefillRouteCheck(DP_ROWS, rank // 4, device)")
    replace('''                if rank == 4 and layer == 1:
                    current_mask[0] = True''',
            '''                if rank == 4 and layer == 1:
                    current_mask[4] = True
                if rank == 12 and layer == 2:
                    current_mask[0] = True''')
    replace("current_mask, group, BOUND, dist)","current_mask, group, limit, dist)")
    replace("                cap = BOUND","                cap = state.receive_limit")
    replace('and 1 active rows from scheduler-idle DP ranks', 'and 2 active rows beyond their padded DP source limits')
    replace('''        "distribution": mode, "layers_per_batch": LAYERS,''',
            '''        "distribution": mode, "layers_per_batch": LAYERS, "dp_rows": DP_ROWS,
        "local_rows": len(ids_cpu), "local_active_rows": int(active_cpu.sum()), "recv_limit": limit,''')
    return source


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("base","output"):
        p.add_argument(x,type=Path)
    a=p.parse_args()
    s=prepare(a.base.read_text())
    compile(s,str(a.output),"exec")
    a.output.write_text(s)
