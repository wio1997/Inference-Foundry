"""Backport the three CANN 9.3 model-operator selections from #1151."""

import argparse
from hashlib import sha256
from pathlib import Path


ROPE = "inplace_partial_rotary_mul.py"
MHC = "mhc_post_dpskv4.py"
ROUTER = "moe_gating_top_k.py"
DIGESTS = {
    ROPE: "3e0dfda62066856b1808c6397c72503ad4c52136db7a0a77fcedc72413a4b3cd",
    MHC: "38c763145cb3e14ff0dba2c3a772d001e48803b186c1e6d4ca61c9e245652e7c",
    ROUTER: "f89614b7181ef967d87c626706778b4dbe5bfe91b34367c2dd936381ebfce964",
}


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one anchor: {old.strip()}")
    return text.replace(old, new, 1)


def add_cann93_impl(text, operator, implementation):
    anchor = '    else:\n        raise RuntimeError(\n'
    text = replace_once(
        text, anchor, '    elif cann_version.startswith("9.3."):\n'
        '        backend = "cann_ops_transformers_cann930"\n' + anchor,
    )
    registration = f'@register_impl("{operator}", "cann_ops_transformers_cann920")'
    return replace_once(text, registration, implementation + "\n\n" + registration)


def prepare(source, output):
    outputs = {}
    for name, digest in DIGESTS.items():
        raw = (source / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected installed CANN wrapper: {name}")
        text = raw.decode().replace("expected CANN 9.1.x or 9.2.x", "expected CANN 9.1.x, 9.2.x, or 9.3.x")
        if name == ROPE:
            text = add_cann93_impl(text, "rope.inplace_partial_rotary_mul", '''@register_impl("rope.inplace_partial_rotary_mul", "cann_ops_transformers_cann930")
def _cann_9_3_inplace_partial_rotary_mul(x, cos, sin, **kwargs):
    if not detect_cann_version().startswith("9.3."):
        raise RuntimeError("Native partial rotary requires CANN 9.3.x")
    from sglang_cann93_partial_rotary import rotate_partial

    return rotate_partial(x, cos, sin, **kwargs)''')
        elif name == MHC:
            text = add_cann93_impl(text, "hyper_conn.mhc_post_dpskv4", '''@register_impl("hyper_conn.mhc_post_dpskv4", "cann_ops_transformers_cann930")
def _cann_9_3_mhc_post(x, residual, post, comb):
    if not detect_cann_version().startswith("9.3."):
        raise RuntimeError("Native mHC post requires CANN 9.3.x")
    from cann_ops_transformer.ops import mhc_post

    return mhc_post(residual, comb, x, post)''')
        else:
            text = replace_once(text, 'elif cann_version.startswith("9.2."):', 'elif cann_version.startswith(("9.2.", "9.3.")):')
            text = replace_once(text, 'if not cann_version.startswith("9.2."):', 'if not cann_version.startswith(("9.2.", "9.3.")):')
            text = replace_once(text, "requires CANN 9.2.x, got", "requires CANN 9.2.x or 9.3.x, got")
            text = replace_once(text, "    if norm_type == 2:\n", '    if norm_type == 2 and cann_version.startswith("9.2."):\n')
            anchor = '    op = getattr(torch.ops.npu, "npu_moe_gating_top_k", None)\n'
            text = replace_once(text, anchor, '''    if (
        cann_version.startswith("9.3.") and norm_type == 2
        and input_ids is None and tid2eid is None and k_group == group_count == 1
    ):
        # The non-hash, ungrouped reference is a device-only composition.
        # Avoid the A3 fused kernel fault seen while capturing the 1017 model.
        reference = get_impl_by_name("moe.moe_gating_top_k", "torch_native")
        return reference(
            x, k, bias=bias, k_group=k_group, group_count=group_count,
            group_select_mode=group_select_mode, renorm=renorm, norm_type=norm_type,
            out_flag=out_flag, routed_scaling_factor=routed_scaling_factor, eps=eps,
        )
''' + anchor)
        compile(text, name, "exec")
        outputs[name] = text
    output.mkdir(exist_ok=False)
    for name, text in outputs.items():
        (output / name).write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
