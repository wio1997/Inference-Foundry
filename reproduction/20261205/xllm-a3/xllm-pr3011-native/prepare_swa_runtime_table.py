"""Use runtime page-table strides and widths in the two variable-shape SWA kernels."""

import hashlib
from pathlib import Path
import sys


SOURCES = {
    "prefill_swa.py": ("9dc4fa20de92d49c6e5a0fed4424293b0976570c564d99c449047e4b47f12d13",
                       "_pack_prefill_swa_kernel", ("TABLE_ROW", "TABLE_WIDTH")),
    "private_swa.py": ("322e8d366f641040ff411b2a9d386fda71316deaf3107fa64daef7620a02a25f",
                        "_private_swa_metadata_kernel", ("TABLE_ROWS", "COLUMNS")),
}


def render(source, metadata):
    wanted, kernel, parameters = metadata
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != wanted:
        raise ValueError(f"Expected the measured PR #3011 source: {source.name}")
    code = data.decode()
    anchor = f"@triton.jit\ndef {kernel}("
    if code.count(anchor) != 1:
        raise ValueError(f"Expected one SWA kernel decorator: {kernel}")
    attrs = ", ".join(f'"{param}"' for param in parameters)
    code = code.replace(anchor, f"@triton.jit(do_not_specialize=[{attrs}])\ndef {kernel}(")
    for name in parameters:
        signature = f"    {name}: tl.constexpr,\n"
        if code.count(signature) != 1:
            raise ValueError(f"Expected one scalar page-table argument: {name}")
        code = code.replace(signature, f"    {name},\n")
    compile(code, source.name, "exec")
    return code


if __name__ == "__main__":
    source, output = (Path(p) for p in sys.argv[1:])
    output.mkdir()
    for name, attrs in SOURCES.items():
        (output / name).write_text(render(source / name, attrs))
