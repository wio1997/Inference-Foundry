"""Reuse the pinned routed MegaMoE only for synchronized eager replay tail rows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


MODEL_SHA = "fc1bc05316946bd9cce4d9b127246aa6ec60e22d6a46ba93cbe81ee87e467dbe"
FUSEEP_SHA = "bef1dc75d2f41048e8a30e4d9c1240ac67b104fe6b7a6862404ed4d60cb09a88"
ROUTED_SHA = "42cc472f1bbb91016ab38a211411ed73483320a04d8d5b3d34ee70981069675a"
HC_SHARD_SHA = "c58696ff9e2485765f0c03656f44b10c6f801fee9cda8b96c94ed7a16547dfae"
SWITCH = "SGLANG_TASK18_SWATAIL_NATIVE_MOE"
CALL = """                            state = forward_hc_rows(
                                self.layers[i], positions=positions, state=state,
                                input_ids=input_ids, forward_batch=forward_batch,
                                input_ids_global=input_ids_global, layout=hc_rows)
"""
PREFIX = """                            moe_scope = nullcontext()
                            if (
                                _TASK18_SWATAIL_NATIVE_MOE and saved_dp is not None
                                and forward_batch.is_extend_in_batch
                                and not get_is_capture_mode() and not tail_in_graph
                            ):
                                from sglang.srt.hardware_backend.npu.moe.fuseep_dsv41 import replay_tail_mega_moe
                                moe_scope = replay_tail_mega_moe(late_dp_counts, hc_rows.size)
                            with moe_scope:
"""
API = """
_in_replay_tail_rows = ContextVar("task18_replay_tail_rows", default=0)
_replay_tail_logged = {}
_replay_tail_steps = 0


def replay_tail_dispatch_rows(late_counts, attention_tp_size):
    # enter_late_layer_dp installs the same real row vector on every EP rank.
    # RowLayout.shard allocates ceil(local_tokens / attention_tp_size) rows.
    if attention_tp_size != 4 or len(late_counts) != 4:
        return 0
    if any(type(n) is not int or n < 0 or n > 128 for n in late_counts):
        return 0
    return (max(late_counts) + attention_tp_size - 1) // attention_tp_size


@contextmanager
def replay_tail_mega_moe(late_counts, attention_tp_size):
    rows = replay_tail_dispatch_rows(late_counts, attention_tp_size)
    token = _in_replay_tail_rows.set(rows)
    try:
        yield
    finally:
        _in_replay_tail_rows.reset(token)


def _note_replay_tail_moe(layer, rows, local_rows):
    global _replay_tail_steps
    first_layer = _replay_tail_logged.setdefault("first_layer", layer.layer_id)
    if layer.layer_id != first_layer:
        return
    _replay_tail_steps += 1
    if _replay_tail_steps % 16 == 1:
        from time import time_ns

        print(f"TASK18_SWATAIL_NATIVE_MOE rank={get_parallel().tp_rank} "
              f"layer={layer.layer_id} local_rows={local_rows} dispatch_rows={rows} "
              f"step={_replay_tail_steps} wall_ns={time_ns()}", flush=True)

"""
NATIVE_BRANCH = """    if routed_mega_moe is not None and routing_contract == (400, 6):
        replay_rows = _in_replay_tail_rows.get()
        if replay_rows:
            out = routed_mega_moe(hidden_states, topk_output, dispatch_rows=replay_rows)
            _note_replay_tail_moe(layer, replay_rows, hidden_states.shape[0])
            return out
"""


def digest(data):
    return sha256(data).hexdigest()


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected source anchor: {old[:96]!r}")
    return text.replace(old,new,1)


def render(model_source, wrapper_source):
    if digest(model_source)!=MODEL_SHA or digest(wrapper_source)!=FUSEEP_SHA:
        raise ValueError("The selected model or FuseEP binding was changed")
    model=model_source.decode()
    native=wrapper_source.decode()
    model=replace_one(model,"class DeepseekV4DecoderLayerBase(nn.Module):\n",
                       f'_TASK18_SWATAIL_NATIVE_MOE = os.environ.get("{SWITCH}") == "1"\n\n\n'
                       'class DeepseekV4DecoderLayerBase(nn.Module):\n')
    model=replace_one(model,CALL,PREFIX+"".join("    "+line for line in CALL.splitlines(keepends=True)))
    anchor='\n\nclass PrefillRouteWorkspace:\n'
    native=replace_one(native,anchor,"\n\n"+API+anchor)
    key='    routed_mega_moe = getattr(layer, "task18_routed_mega_moe", None)\n'
    native=replace_one(native,key,key+NATIVE_BRANCH)
    return model,native


def verify_helper(native):
    # Exercise the actual emitted function, not a second implementation.
    parts=native[native.index("def replay_tail_dispatch_rows("):native.index("@contextmanager\ndef replay_tail_mega_moe")]
    scope={}
    exec(compile(parts,"<tail-size-helper>","exec"),scope)
    rows=scope["replay_tail_dispatch_rows"]
    samples=[((128,128,128,128),4,32),((0,128,0,128),4,32),((16,8,0,4),4,4),
             ((0,0,0,0),4,0),((128,8192,0,0),4,0),((128,-1,128,128),4,0),
             ((128,128,128,128),8,0),((128,128),4,0)]
    for vector,tp,expected in samples:
        command=rows(vector,tp)
        assert command==expected and (not command or all((n+3)//4<=command for n in vector))
    return len(samples)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("model","wrapper","routed","hc_shard","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    if digest(args.routed.read_bytes())!=ROUTED_SHA or digest(args.hc_shard.read_bytes())!=HC_SHARD_SHA:
        raise ValueError("Expected the admitted routed expert and HC row layout")
    model,native=render(args.model.read_bytes(),args.wrapper.read_bytes())
    shapes=verify_helper(native)
    args.output.mkdir()
    for filename,source in (("deepseek_v4.py",model),("fuseep_dsv41.py",native)):
        compile(source,filename,"exec")
        (args.output/filename).write_text(source)
    print(json.dumps({
        "reference_model_sha256":MODEL_SHA,"reference_fuseep_sha256":FUSEEP_SHA,
        "candidate_model_sha256":digest(model.encode()),"candidate_fuseep_sha256":digest(native.encode()),
        "hc_shard_sha256":HC_SHARD_SHA,"routed_expert_sha256":ROUTED_SHA,
        "common_shape_cases":shapes,"switch":SWITCH,
        "scope":"CPU emitted-source and common EP shape preflight. Device activation, numeric quality and performance still require a real run.",
    },indent=2))
