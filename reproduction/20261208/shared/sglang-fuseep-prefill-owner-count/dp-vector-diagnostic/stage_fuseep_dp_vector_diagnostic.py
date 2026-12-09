"""Clone the measured spare control and log the actual global eager DP vectors."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import stage_fuseep_batch_validation_formal as common

ANCHOR = '''        if not _is_cuda:
            return self._forward_impl(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope
'''
OBSERVE = '''        if not _is_cuda:
            if _is_npu and forward_batch.global_num_tokens_cpu is not None:
                from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch
                from sglang.srt.model_executor.runner import get_is_capture_mode
                from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph

                if (get_parallel().moe_ep_group.device_group.rank() == 0
                        and get_is_extend_in_batch() and not get_is_capture_mode()
                        and not is_in_breakable_cuda_graph()):
                    import time

                    raw = tuple(forward_batch.global_num_tokens_cpu)
                    padded = tuple(forward_batch.global_num_tokens_padded_cpu or raw)
                    effective = tuple(get_dp_global_num_tokens() or ())
                    logger.info("TASK18_DP_VECTOR at=%.6f raw=%s padded=%s used=%s",
                                time.time(), raw, padded, effective)
            return self._forward_impl(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope
'''


def bind(wrapper, model):
    if model.count(ANCHOR) != 1:
        raise ValueError("Expected the selected version's eager-model entry")
    if not re.search(r"^logger\s*=", model, re.MULTILINE):
        raise ValueError("Expected the control model's logger")
    return wrapper, model.replace(ANCHOR, OBSERVE, 1)


def collect(stage, output):
    path=stage/"runtime/baseline/sglang/server.log"
    raw=path.read_bytes()
    lines=raw.decode(errors="replace")
    pattern=re.compile(r"TASK18_DP_VECTOR at=([\d.]+) raw=\(([^)]+)\) padded=\(([^)]+)\) used=\(([^)]*)\)")
    rows=[]
    for match in pattern.finditer(lines):
        at, a,b,c=match.groups()
        def vector(value):
            return tuple(map(int, (x.strip() for x in value.split(",") if x.strip())))
        rows.append(dict(unix_time=float(at),raw=vector(a),padded=vector(b),used=vector(c)))
    if not rows:
        raise ValueError("The diagnostic did not record an eager Extend vector")
    counts=Counter(tuple(row["used"]) for row in rows)
    result={
        "scope":"Leader rank only; diagnostic eager global Extend vector. Runtime logs are not a throughput score.",
        "engine_log_sha256":sha256(raw).hexdigest(),
        "total_records":len(rows),
        "distinct_vector_counts":[dict(dp_rows=key,count=count) for key,count in counts.most_common()],
        "observations":rows,
    }
    output.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("stage","collect"))
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    p=cli.parse_args()
    if p.action=="stage":
        common.bind=bind
        common.stage(p.input.resolve(strict=True),p.output.resolve(strict=True))
        (p.output / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    else:
        collect(p.input,p.output)
