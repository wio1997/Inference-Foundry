"""Apply DeepSeek 1017's interleaved partial RoPE without the vendor binding."""

# Adapted from xLLM's npu/triton_adapter/kernels/rope_inplace.py, Apache-2.0.
import triton
import triton.language as tl
from triton.language.extra.cann.extension import extract_slice, insert_slice


@triton.jit(do_not_specialize=["heads", "token_stride", "head_stride", "cos_stride", "sin_stride"])
def _rotate_interleaved(
    x, cos, sin, heads, token_stride, head_stride, cos_stride, sin_stride,
    start: tl.constexpr, width: tl.constexpr,
):
    program = tl.program_id(0)
    token = program // heads
    head = program % heads
    col = tl.arange(0, width)
    row = token.to(tl.int64) * token_stride + head.to(tl.int64) * head_stride + start + col
    state = tl.load(x + row).to(tl.float32)
    cosine = tl.load(cos + token.to(tl.int64) * cos_stride + col).to(tl.float32)
    sine = tl.load(sin + token.to(tl.int64) * sin_stride + col).to(tl.float32)
    even = extract_slice(state, [0], [width // 2], [2])
    odd = extract_slice(state, [1], [width // 2], [2])
    rotated = tl.zeros([width], dtype=tl.float32)
    rotated = insert_slice(rotated, -odd, [0], [width // 2], [2])
    rotated = insert_slice(rotated, even, [1], [width // 2], [2])
    tl.store(x + row, (state * cosine + rotated * sine).to(x.dtype.element_ty))


def rotate_partial(x, cos, sin, *, rotary_mode="interleave", partial_slice=None):
    """Use the Triton path for the model's 4D query and KV views."""
    start, end = partial_slice if partial_slice is not None else (0, x.shape[-1])
    width = end - start
    tokens, _, heads, columns = x.shape
    expected = (tokens, 1, 1, width)
    if (
        rotary_mode != "interleave" or x.shape[1] != 1 or width != 64
        or not 0 <= start < end <= columns
        or tuple(cos.shape) != expected or tuple(sin.shape) != expected
        or any(t.stride(-1) != 1 for t in (x, cos, sin))
    ):
        raise ValueError("Unexpected DeepSeek 1017 partial rotary geometry")
    if tokens and heads:
        _rotate_interleaved[(tokens * heads,)](
            x, cos, sin, heads, x.stride(0), x.stride(2), cos.stride(0), sin.stride(0),
            start, width,
        )
    return x
