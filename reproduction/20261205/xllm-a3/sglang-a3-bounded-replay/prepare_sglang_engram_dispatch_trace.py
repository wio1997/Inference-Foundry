"""Instrument the measured Engram gate selection without changing dispatch."""

import argparse
from hashlib import sha256
from pathlib import Path


EXPECTED_SOURCE = "abace56640df888985e2e43b8101b54f6b7a825e6a696579e1c379114f34c243"
SWITCH = '_NPU_FUSED_ENGRAM_GATE = os.environ.get("SGLANG_NPU_FUSED_ENGRAM_GATE") == "1"\n'
GUARD_START = "    if (\n        _NPU_FUSED_ENGRAM_GATE\n"
GUARD_END = "    ):\n        return fused_engram_gate_npu(\n"
TRACE = """    )
    if _ENGRAM_DISPATCH_TRACE and len(_ENGRAM_DISPATCH_SHAPES) < 12:
        weight_summary = tuple((tuple(w.shape), str(w.dtype), w.is_contiguous(),
                                w.device == x.device) for w in (q_weight, k_weight))
        ids_summary = None if input_ids is None else (
            tuple(input_ids.shape), str(input_ids.dtype), input_ids.is_contiguous(),
            input_ids.device == x.device, image_token_id is not None,
        )
        summary = (eligible_npu_gate, str(x.device.type),
                   tuple(x.shape), str(x.dtype), x.is_contiguous(),
                   tuple(kv.shape), str(kv.dtype), kv.is_contiguous(), kv.device == x.device,
                   weight_summary, ids_summary)
        if summary not in _ENGRAM_DISPATCH_SHAPES:
            _ENGRAM_DISPATCH_SHAPES.add(summary)
            logger.info("[engram_gate_dispatch] eligible=%s device=%s "
                        "x_shape=%s x_dtype=%s x_contiguous=%s "
                        "kv_shape=%s kv_dtype=%s kv_contiguous=%s kv_same_device=%s "
                        "weights=%s ids=%s", *summary)
    if eligible_npu_gate:
        return fused_engram_gate_npu(
"""


def replace_once(text, previous, updated):
    if text.count(previous) != 1:
        raise ValueError("The verified Engram source no longer has the expected dispatch boundary")
    return text.replace(previous, updated)


def prepare(src, dst):
    raw = src.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED_SOURCE:
        raise ValueError("Unexpected deployed Engram source revision")
    text = replace_once(raw.decode(), SWITCH, SWITCH +
                        '_ENGRAM_DISPATCH_TRACE = os.environ.get("SGLANG_ENGRAM_DISPATCH_TRACE") == "1"\n'
                        "_ENGRAM_DISPATCH_SHAPES = set()\n"
                        "if _ENGRAM_DISPATCH_TRACE:\n"
                        '    logger.info("[engram_gate_dispatch_probe_loaded]")\n')
    text = replace_once(text, GUARD_START, GUARD_START.replace("if (", "eligible_npu_gate = (", 1))
    text = replace_once(text, GUARD_END, TRACE)
    compile(text, dst.name, "exec")
    with dst.open("x") as out:
        out.write(text)
    return sha256(dst.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(prepare(args.source, args.output))
