"""Supply the bound SparseMLA provider's CPU query offsets for ragged verification."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE_SHA256 = "133bbaf267be72e78870e79ec31d70e66cc83250ea29b368a963b34faad45180"


def prepare(source: Path) -> str:
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected Ascend DSV4 attention source")
    code = raw.decode()
    replacements = (
        (
            "            verify_lens=verify_lens,\n            effective_verify_lens_cpu=",
            "            verify_lens=verify_lens,\n            verify_lens_cpu=verify_lens_cpu,\n"
            "            effective_verify_lens_cpu=",
        ),
        (
            "        attn_seq_lens = ctx.live_seq_lens\n",
            """            # Include the padded slots represented in the device Q offsets.
            # Reuse the host lengths already read for compressor metadata.
            host_lengths = ctx.verify_lens_cpu
            fm.actual_seq_lengths_q_pa_cpu = torch.cat(
                (host_lengths.new_zeros(1), torch.cumsum(host_lengths, 0, dtype=torch.int32))
            )
        attn_seq_lens = ctx.live_seq_lens
""",
        ),
        (
            "            fm.actual_seq_lengths_q_pa_cpu = None\n        elif (\n"
            "            forward_batch.forward_mode.is_target_verify()\n",
            "            fm.actual_seq_lengths_q_pa_cpu = fm.actual_seq_lengths_q_pa.cpu()\n"
            "        elif (\n            forward_batch.forward_mode.is_target_verify()\n",
        ),
    )
    for old, revised in replacements:
        if code.count(old) != 1:
            raise ValueError("Unexpected SparseMLA metadata source anchor")
        code = code.replace(old, revised, 1)
    compile(code, source.name, "exec")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", type=Path)
    args = parser.parse_args()
    revised = prepare(args.backend)
    args.backend.write_text(revised)
