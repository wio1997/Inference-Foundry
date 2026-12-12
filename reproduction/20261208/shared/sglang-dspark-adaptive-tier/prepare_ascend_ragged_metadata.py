"""Preserve the exact host query-length mirror for Ascend ragged replay."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace


NATIVE_SHA = "133bbaf267be72e78870e79ec31d70e66cc83250ea29b368a963b34faad45180"
METADATA_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py"


def render(source):
    if sha256(source).hexdigest() != NATIVE_SHA:
        raise ValueError("Unexpected Ascend attention backend source")
    text = source.decode()
    ctx = "            verify_lens=verify_lens,\n            effective_verify_lens_cpu=effective_verify_lens_cpu,\n"
    boundary = "            )\n        attn_seq_lens = ctx.live_seq_lens\n"
    assert text.count(ctx) == 1 and text.count(boundary) == 1
    text = text.replace(ctx, ctx.replace("            effective_verify_lens_cpu=", "            verify_lens_cpu=verify_lens_cpu,\n            effective_verify_lens_cpu="), 1)
    # The replay context already reads the CPU verify lengths for compression.
    # Keep the ghost-slot Q geometry: effective_verify_lens_cpu drops ghost KV
    # writes, but the captured Q indptr still includes their query lengths.
    text = text.replace(boundary, '''            )
            lengths_cpu = ctx.verify_lens_cpu
            fm.actual_seq_lengths_q_pa_cpu = torch.cat((
                lengths_cpu.new_zeros(1), lengths_cpu.cumsum(0, dtype=torch.int32),
            ))
        attn_seq_lens = ctx.live_seq_lens
''', 1)
    compile(text, METADATA_MOUNT, "exec")
    return text


def check(source):
    import torch

    code = render(source)
    method, = (node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.FunctionDef)
               and node.name == "_refresh_graph_seq_metadata")
    scope = {"torch": torch}
    exec(ast.unparse(method), scope)
    refresh = scope[method.name]
    ns = SimpleNamespace
    for lengths, raw_bs, idle in (((1,), 1, False), ((1, 2, 3, 4), 2, False),
                                  ((5, 4, 3, 2), 4, False), ((4, 2, 3, 1), 0, True)):
        cpu = torch.tensor(lengths, dtype=torch.int32)
        indptr = torch.cat((cpu.new_zeros(1), cpu.cumsum(0, dtype=torch.int32)))
        live = torch.tensor([32768 if i < raw_bs and not idle else 0 for i in range(len(lengths))], dtype=torch.int32)
        effective = cpu.clone()
        effective[raw_bs:].zero_()
        fm = ns(actual_seq_lengths_q_pa=torch.empty_like(indptr), actual_seq_lengths_q_pa_cpu=None,
                actual_seq_lengths_kv=torch.empty_like(live))
        ctx = ns(fm=fm, ragged_layout=ns(qo_indptr_device=indptr), verify_lens_cpu=cpu,
                 effective_verify_lens_cpu=effective, device="cpu", live_seq_lens=live,
                 live_seq_lens_cpu=live, final_seq_lens_cpu=live + effective,
                 graph_mode=ns(is_target_verify=lambda: True))
        refresh(None, ctx)
        assert torch.equal(fm.actual_seq_lengths_q_pa_cpu, indptr)
        assert torch.equal(fm.actual_seq_lengths_q_pa, indptr)
        assert int((fm.actual_seq_lengths_q_pa_cpu[1:] - fm.actual_seq_lengths_q_pa_cpu[:-1]).max()) == max(lengths)
    live = torch.tensor([32768], dtype=torch.int32)
    previous = torch.tensor([0, 1], dtype=torch.int32)
    fm = ns(actual_seq_lengths_q_pa_cpu=previous, actual_seq_lengths_kv=torch.empty_like(live))
    refresh(None, ns(fm=fm, ragged_layout=None, live_seq_lens=live, final_seq_lens_cpu=live,
                     bs=1, graph_mode=ns(is_target_verify=lambda: False)))
    assert fm.actual_seq_lengths_q_pa_cpu is previous
    return {"scope": "Native Ascend source rendered and executed through a CPU replay metadata fixture under the pinned image. Full target graph validation is separate.",
            "native_sha256": NATIVE_SHA, "candidate_sha256": sha256(code.encode()).hexdigest(),
            "ragged_cases": 4, "uniform_preservation_cases": 1, "uses_existing_cpu_verify_lengths": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    print(json.dumps(check(parser.parse_args().native.read_bytes()), indent=2))
