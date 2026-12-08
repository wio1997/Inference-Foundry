"""Extend the frozen 1017 FuseEP adapter only for the 40K eager Prefill candidate."""

from hashlib import sha256
from pathlib import Path
import sys


ORIGINAL = "006ef9979dcd9a8c3c971ee1f339ff68abed5312fe397303a2b960c213af0769"


def prepare(source, destination):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != ORIGINAL:
        raise ValueError("The mounted adapter is different from the failed 40K run")
    code = raw.decode()
    marker = "_loaded = False\n"
    original = """    if (hidden_states.shape[0] > 2048
            or routing_contract not in {(400, 6), (128, 3)}
            or topk_output.topk_ids.shape[-1] != layer.top_k):
        raise ValueError(
            f"Unexpected 1017 target/draft routing: E/K={routing_contract}, "
            f"rows={hidden_states.shape[0]}, observedK={topk_output.topk_ids.shape[-1]}")
"""
    revised = """    rows = hidden_states.shape[0]
    if routing_contract not in {(400, 6), (128, 3)} or topk_output.topk_ids.shape[-1] != layer.top_k:
        raise ValueError(
            f"Unexpected 1017 target/draft routing: E/K={routing_contract}, "
            f"rows={rows}, observedK={topk_output.topk_ids.shape[-1]}")
    if rows > 2048:
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens, get_is_extend_in_batch

        parallel = get_parallel()
        global_tokens = get_dp_global_num_tokens()
        if (routing_contract != (400, 6) or rows > 2560 or not get_is_extend_in_batch()
                or parallel.attn_tp_size != 4 or parallel.attn_dp_size != 4
                or parallel.moe_ep_size != 16 or global_tokens is None
                or not 8192 < max(global_tokens) <= 10240):
            raise ValueError(f"Unexpected 1017 wide prefill rows={rows}, E/K={routing_contract}")
        global _wide_prefill_logged
        if not _wide_prefill_logged:
            print(f"TASK18_FUSEEP_WIDE_PREFILL rows={rows} dp_rows={max(global_tokens)}",
                  flush=True)
            _wide_prefill_logged = True
"""
    if code.count(marker) != 1 or code.count(original) != 1:
        raise ValueError("The adapter anchors differ from the checked source")
    patched = code.replace(marker, marker + "_wide_prefill_logged = False\n").replace(original, revised)
    compile(patched, str(destination), "exec")
    with destination.open("x") as stream:
        stream.write(patched)


if __name__ == "__main__":
    prepare(*(Path(arg) for arg in sys.argv[1:]))
