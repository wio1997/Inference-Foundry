"""Sample the existing exact-owner path on one host without changing routing."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import stage_fuseep_batch_validation_formal as common

SPOOL = '''

_owner_trace_occurrences = {}
_owner_trace_sink = None


def _write_owner_trace(rank, spool):
    directory = Path("/task/fuseep-owner-arrival")
    directory.mkdir(exist_ok=True)
    with (directory / f"rank-{rank:02d}.jsonl").open("a", buffering=1) as output:
        while True:
            output.write(json.dumps(spool.get(), separators=(",", ":")) + "\\n")


def _owner_trace_sample(layer_id, global_tokens, dist, group):
    if layer_id is None or global_tokens is None:
        return None
    rows = tuple(int(x) for x in global_tokens)
    key = rows, layer_id
    ordinal = _owner_trace_occurrences.get(key, 0)
    _owner_trace_occurrences[key] = ordinal + 1
    global _owner_trace_sink
    if _owner_trace_sink is None:
        _owner_trace_sink = SimpleQueue()
        Thread(target=_write_owner_trace, args=(dist.get_rank(group), _owner_trace_sink), daemon=True).start()
    if ordinal not in (2, 3, 5, 8, 12, 16):
        return None
    return (dist.get_rank(group), rows, layer_id, ordinal)
'''


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected owner source at {old[:70]}")
    return text.replace(old, new, 1)


def bind(wrapper, model):
    wrapper=edit(wrapper,"from pathlib import Path\n",
                 "from pathlib import Path\nimport json\nfrom queue import SimpleQueue\nfrom threading import Thread\nfrom time import monotonic_ns\n")
    wrapper=edit(wrapper,"\ndef _exact_owner_capacity(ids, active, group, global_limit, dist):",
                 SPOOL+"\n\ndef _exact_owner_capacity(ids, active, group, global_limit, dist, layer_id=None, global_tokens=None):")
    wrapper=edit(wrapper,'''    counts = owner_counts(ids.contiguous(), active.contiguous())
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=histogram_group(group))
''','''    sample = _owner_trace_sample(layer_id, global_tokens, dist, group)
    started = monotonic_ns() if sample is not None else 0
    counts = owner_counts(ids.contiguous(), active.contiguous())
    communicator = histogram_group(group)
    arrived = monotonic_ns() if sample is not None else 0
    dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=communicator)
    enqueued = monotonic_ns() if sample is not None else 0
''')
    wrapper=edit(wrapper,'''    received = int(torch.where(invalid > 0, -invalid, maximum).item())
    if received < 0:''','''    received = int(torch.where(invalid > 0, -invalid, maximum).item())
    if sample is not None:
        ended = monotonic_ns()
        rank, rows, layer, ordinal = sample
        _owner_trace_sink.put({
            "rank":rank, "dp_rows":rows, "layer":layer, "ordinal":ordinal,
            "start_ns":started, "arrive_ns":arrived, "enqueue_return_ns":enqueued,
            "readback_end_ns":ended, "source_rows":ids.shape[0], "exact_receive":received,
        })
    if received < 0:''')
    wrapper=edit(wrapper,"        return _exact_owner_capacity(ids, active, group, global_limit, dist)",
                 "        return _exact_owner_capacity(ids, active, group, global_limit, dist, layer_id, global_tokens)")
    return wrapper,model


def summaries(folders):
    groups=defaultdict(dict)
    for file in folders.glob("rank-??.jsonl"):
        ident=int(file.stem.split("-")[-1])
        for line in file.read_text().splitlines():
            record=json.loads(line)
            key=tuple(record["dp_rows"]),record["layer"],record["ordinal"]
            if record["rank"]!=ident or ident in groups[key]:
                raise ValueError(f"Duplicate or invalid trace identity: {ident}, {key}")
            stamps=[record[k] for k in ("start_ns","arrive_ns","enqueue_return_ns","readback_end_ns")]
            if stamps!=sorted(stamps):
                raise ValueError("A rank clock moved backwards")
            groups[key][ident]=record
    complete=[]
    incomplete=[]
    for key,ranks in sorted(groups.items()):
        if set(ranks)!=set(range(16)):
            incomplete.append(dict(dp_rows=key[0],layer=key[1],ordinal=key[2],rank_count=len(ranks)))
            continue
        records=list(ranks.values())
        if len({r["exact_receive"] for r in records})!=1:
            raise ValueError(f"Different collective results in a proposed match: {key}")
        first=min(records,key=lambda r:r["arrive_ns"])
        last=max(records,key=lambda r:r["arrive_ns"])
        tail=max(x["readback_end_ns"] for x in records)
        if tail < last["arrive_ns"]:
            raise ValueError(f"An exact reduction completed before all ranks called it: {key}")
        complete.append(dict(dp_rows=key[0],layer=key[1],ordinal=key[2],exact_receive=first["exact_receive"],
            arrival_spread_ms=(last["arrive_ns"]-first["arrive_ns"])/1e6,
            first_rank=first["rank"],last_rank=last["rank"],
            post_last_submit_ms=(tail-last["arrive_ns"])/1e6,
            first_rank_readback_ms=(first["readback_end_ns"]-first["arrive_ns"])/1e6,
            ranks=records))
    if not complete:
        raise ValueError("No complete EP16 arrival group")
    cohorts={}
    for n in sorted({sum(x>128 for x in s["dp_rows"]) for s in complete}):
        selected=[s for s in complete if sum(x>128 for x in s["dp_rows"])==n]
        fields=("arrival_spread_ms","post_last_submit_ms","first_rank_readback_ms","exact_receive")
        cohorts[str(n)]={"matched_samples":len(selected),
             **{x:{"median":median(e[x] for e in selected),"maximum":max(e[x] for e in selected)} for x in fields}}
    return {"scope":"Common-host CPU timestamps around existing EP16 owner-count calls. Enqueue timestamps do not mark device execution start.",
            "complete_group_count":len(complete),"incomplete_groups":incomplete,"cohorts":cohorts,"matches":complete}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("stage","collect"))
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    a=p.parse_args()
    if a.action=="stage":
        common.bind=bind
        common.stage(a.source.resolve(strict=True),a.target.resolve(strict=True))
        (a.target/"runtime/baseline/sglang").mkdir(parents=True,exist_ok=True)
    else:
        a.target.write_text(json.dumps(summaries(a.source),indent=2)+"\n")
