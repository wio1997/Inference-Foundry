"""Prepare a 32-row replay-tail context without enabling native Decode routing."""

import argparse
import json
from pathlib import Path

from prepare_cold64_swa_tail_native_moe import (
    API, CALL, HC_SHARD_SHA, MODEL_SHA, NATIVE_BRANCH, PREFIX, ROUTED_SHA, SWITCH,
    digest, replace_one, verify_helper,
)


FUSEEP_SHA = "2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30"
STARTUP_SHA = "1edf0efd4debd22d7ffba9fb9210a38a7d9814730383d0a0e5fe3e0090288789"
OUTPUTS = ("deepseek_v4.py","fuseep_dsv41.py","sglang_mega_moe_routed.py","a3_fuseep_startup.py")


def render(model_source,wrapper_source,routed_source,startup_source):
    pins=(MODEL_SHA,FUSEEP_SHA,ROUTED_SHA,STARTUP_SHA)
    for filename,source,pin in zip(OUTPUTS,(model_source,wrapper_source,routed_source,startup_source),pins):
        if digest(source)!=pin:
            raise ValueError(f"Expected the admitted cold32 source for {filename}")
    model,wrapper,routed,startup=(s.decode() for s in (model_source,wrapper_source,routed_source,startup_source))
    marker="class DeepseekV4DecoderLayerBase(nn.Module):\n"
    model=replace_one(model,marker,f'_TASK18_SWATAIL_NATIVE_MOE = os.environ.get("{SWITCH}") == "1"\n\n\n'+marker)
    model=replace_one(model,CALL,PREFIX+"".join("    "+line for line in CALL.splitlines(keepends=True)))

    if "from contextvars import ContextVar\n" not in wrapper:
        old="from contextlib import contextmanager, nullcontext\n"
        wrapper=replace_one(wrapper,old,old+"from contextvars import ContextVar\n")
    marker="\n\nclass PrefillRouteWorkspace:\n"
    wrapper=replace_one(wrapper,marker,"\n\n"+API+marker)
    routing='    routed_mega_moe = getattr(layer, "task18_routed_mega_moe", None)\n'
    wrapper=replace_one(wrapper,routing,
                         '    replay_tail_adapter = getattr(layer, "task18_tail_routed_mega_moe", None)\n'
                         +NATIVE_BRANCH.replace("routed_mega_moe","replay_tail_adapter")+routing)

    routed=replace_one(routed,
        "        if not max(1, rows) <= dispatch_rows <= MAX_ROWS:\n",
        "        if not max(1, rows) <= dispatch_rows <= self.context.num_max_tokens_per_rank:\n")
    routed=replace_one(routed,
        "def prepare_routed_experts(layers, hidden, topk, reference):\n",
        'def prepare_routed_experts(layers, hidden, topk, reference, *, max_rows=MAX_ROWS,\n'
        '                           adapter_attr="task18_routed_mega_moe"):\n')
    anchor="    context = get_symm_buffer_for_mega_moe(\n        group, EXPERTS, MAX_ROWS, TOP_K, HIDDEN, INTERMEDIATE,\n"
    routed=replace_one(routed,anchor,
        "    if not 1 <= hidden.shape[0] <= max_rows <= MAX_ROWS:\n"
        '        raise ValueError("The startup workload exceeds the routed context row limit")\n'
        "    context = get_symm_buffer_for_mega_moe(\n        group, EXPERTS, max_rows, TOP_K, HIDDEN, INTERMEDIATE,\n")
    routed=replace_one(routed,"        layer.task18_routed_mega_moe = adapter\n",
                       "        setattr(layer, adapter_attr, adapter)\n")
    routed=replace_one(routed,
        '    print(f"TASK18_SGLANG_MEGA_MOE_READY rank={group.rank()} layers={len(layers)} max_abs={max_abs}", flush=True)\n',
        '''    if adapter_attr == "task18_tail_routed_mega_moe":
        print(f"TASK18_SWATAIL_CONTEXT_READY rank={group.rank()} max_rows={max_rows} "
              f"ccl_buffer_size={context.ccl_buffer_size} layers={len(layers)} max_abs={max_abs}", flush=True)
    else:
        print(f"TASK18_SGLANG_MEGA_MOE_READY rank={group.rank()} layers={len(layers)} max_abs={max_abs}", flush=True)
''')

    marker="            if os.environ.get('SGLANG_DSV41_ROUTED_MEGA_MOE') == '1':\n"
    startup=replace_one(startup,marker,
        "            native_decode = os.environ.get('SGLANG_DSV41_ROUTED_MEGA_MOE') == '1'\n"
        f"            native_tail = os.environ.get('{SWITCH}') == '1'\n"
        "            if native_decode or native_tail:\n")
    startup=replace_one(startup,"                prepare_routed_experts(target_layers, x, StandardTopKOutput(weights, ids, None), out)\n",
        '''                if native_tail and not native_decode:
                    prepare_routed_experts(
                        target_layers, x, StandardTopKOutput(weights, ids, None), out,
                        max_rows=32, adapter_attr="task18_tail_routed_mega_moe",
                    )
                else:
                    prepare_routed_experts(target_layers, x, StandardTopKOutput(weights, ids, None), out)
''')
    return model,wrapper,routed,startup


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","wrapper","routed","startup","hc_shard","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    assert digest(args.hc_shard.read_bytes())==HC_SHARD_SHA
    sources=render(*(p.read_bytes() for p in (args.model,args.wrapper,args.routed,args.startup)))
    count=verify_helper(sources[1])
    args.output.mkdir()
    for name,text in zip(OUTPUTS,sources):
        compile(text,name,"exec")
        (args.output/name).write_text(text)
    print(json.dumps({
        "output_sha256":{name:digest(text.encode()) for name,text in zip(OUTPUTS,sources)},
        "common_shape_cpu_cases":count,"max_rows_requested_for_tail_context":32,
        "runtime_switch":SWITCH,
        "scope":"Cold32 uses a separate replay-tail attribute and 32-row context. Original Decode route selection is preserved.",
    },indent=2))
