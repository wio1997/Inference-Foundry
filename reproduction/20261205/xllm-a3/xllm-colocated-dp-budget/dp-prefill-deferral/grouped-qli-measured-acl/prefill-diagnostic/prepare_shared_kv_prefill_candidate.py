"""Enable the tested shared-key attention only on the original dense Prefill path."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


ATTENTION_SHA = "17199710098c5ea17336542f20bed3992ce47c85bca75a25ddde796bcfe13b5b"
LAUNCH_SHA = "ea4c53f65c3913b26371b82bf3d04b84aed22412c5f1527fb78110863b4b5ecc"
PROBE_SHA = "8d568bbd37e1b5d9aaeabc442b0b1b1d6aa40cc63b547e2726de02f740bbaa9e"
MEASURED = ((2, 2048, 8192), (2, 8192, 4096), (2, 8192, 16384), (1, 8192, 32768))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Unexpected source digest for {path.name}")
    return data.decode()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected anchor: {old.strip()}")
    return source.replace(old, new, 1)


def integrate(attention, probe):
    source = checked(attention, ATTENTION_SHA)
    tested = checked(probe, PROBE_SHA)
    methods = [node for node in ast.parse(tested).body
               if isinstance(node, ast.FunctionDef) and node.name == "fused_shared_keys"]
    method, = methods
    test_code = ast.get_source_segment(tested, method)
    source = replace_once(
        source, "def _csa2_prefill_weighted_attention(\n",
        test_code + "\n\n\ndef _csa2_prefill_weighted_attention(\n",
    )
    source = replace_once(
        source, "_TRITON_PREFILL_MIN_KEYS = 32768\n",
        "_TRITON_PREFILL_MIN_KEYS = 32768\n"
        '_ENABLE_SHARED_KV_PREFILL = os.environ.get("XLLM_V41_SHARED_KV_PREFILL") == "1"\n'
        f"_SHARED_KV_PREFILL_SHAPES = {MEASURED!r}\n"
        "_SHARED_KV_PREFILL_LOGGED = set()\n",
    )
    anchor = "            kv_cat_f = kv_cat.to(torch.float32)\n"
    branch = """            shared_shape = ratio, q_len, capacity
            if (
                _ENABLE_SHARED_KV_PREFILL and not dsa.is_acl_graph
                and shared_shape in _SHARED_KV_PREFILL_SHAPES
                and q_seq.device.type == "npu" and tuple(q_seq.shape[1:]) == (16, 512)
                and q_seq.dtype == kv_cat.dtype == torch.bfloat16
                and self.sliding_window == 128
                and topk is not None and topk.size(-1) == 512
            ):
                from torch_npu import npu_fused_infer_attention_score

                if shared_shape not in _SHARED_KV_PREFILL_LOGGED:
                    _SHARED_KV_PREFILL_LOGGED.add(shared_shape)
                    logger.info("TASK18_SHARED_KV_PREFILL ratio=%d rows=%d capacity=%d", *shared_shape)
                for start in range(0, q_len, 256):
                    end = min(start + 256, q_len)
                    window = _window_visible_idxs(positions_seq[start:end], col_pos, self.sliding_window)
                    picked = torch.cat((window, topk[seq, start:end]), dim=-1)
                    visible = _picked_row_mask(picked, kv_cat.size(0))
                    result = fused_shared_keys(
                        q_seq[start:end], kv_cat, visible, scale, sinks, fused=npu_fused_infer_attention_score,
                    )
                    out[token_offset + start : token_offset + end].copy_(result)
                token_offset += q_len
                continue

"""
    source = replace_once(source, anchor, branch + anchor)
    compile(source, attention.name, "exec")
    return source


def launch(path):
    source = checked(path, LAUNCH_SHA)
    previous = '''      if [[ "${TASK18_XLLM_PAGED_VERIFY_BUCKETS:-0}" == 1 ]]; then
        python_overlays+=(-e XLLM_V41_CSA2_PAGED_VERIFY_BUCKETS=1)
      fi
'''
    source = replace_once(source, previous, "")
    anchor = "\nfi\nif [[ -n \"$projection_overlay\" ]]; then\n"
    return replace_once(source, anchor, '''
  if [[ "${TASK18_XLLM_PAGED_VERIFY_BUCKETS:-0}" == 1 ]]; then
    python_overlays+=(-e XLLM_V41_CSA2_PAGED_VERIFY_BUCKETS=1)
  fi
  if [[ "${TASK18_XLLM_SHARED_KV_PREFILL:-0}" == 1 ]]; then
    python_overlays+=(-e XLLM_V41_SHARED_KV_PREFILL=1)
  fi
fi
if [[ -n "$projection_overlay" ]]; then
''')


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime", type=Path)
    cli.add_argument("probe", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    new_attention = integrate(args.runtime / "csa2_attention.py", args.probe)
    new_launch = launch(args.runtime / "run-xllm-grouped-recovery.sh")
    args.output.mkdir()
    (args.output / "csa2_attention.py").write_text(new_attention)
    (args.output / "run-xllm-grouped-recovery.sh").write_text(new_launch)
    print(json.dumps({"attention": sha(new_attention.encode()), "launcher": sha(new_launch.encode()),
                      "measured_shapes": MEASURED}, indent=2))
