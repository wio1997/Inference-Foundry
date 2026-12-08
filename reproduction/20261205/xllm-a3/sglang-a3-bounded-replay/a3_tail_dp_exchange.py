"""Exchange tail rows across TP ranks and recover one entry per attention DP group."""

import torch


def gather_a3_tail_rows(local_rows, dp_size, parallel, all_gather_single):
    group = parallel.tp_group
    if dp_size != parallel.attn_dp_size or group.world_size != dp_size * parallel.attn_tp_size:
        raise ValueError("The TP group does not match the A3 attention DP layout")
    payload = torch.tensor([parallel.attn_dp_rank, local_rows], dtype=torch.int64, device="cpu")
    gathered = torch.empty(group.world_size * 2, dtype=torch.int64, device="cpu")
    all_gather_single(gathered, payload, group=group.cpu_group)
    return collapse_a3_tail_rows(gathered.view(-1, 2).tolist(), dp_size, parallel.attn_tp_size)


def collapse_a3_tail_rows(replicas, dp_size, replica_count):
    counts = [None] * dp_size
    frequencies = [0] * dp_size
    for rank, rows in replicas:
        if not 0 <= rank < dp_size or rows < 0:
            raise ValueError("Invalid attention DP rank or tail row count")
        if counts[rank] is not None and rows != counts[rank]:
            raise ValueError(f"Attention TP ranks disagree on tail rows for DP rank {rank}")
        counts[rank] = rows
        frequencies[rank] += 1
    if frequencies != [replica_count] * dp_size:
        raise ValueError("The exchanged row counts do not cover every attention TP rank")
    return counts
