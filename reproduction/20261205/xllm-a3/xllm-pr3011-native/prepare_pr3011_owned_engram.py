"""Reuse the model-owned HC stream for a tiled eager Engram gate."""

import argparse
from hashlib import sha256
from pathlib import Path


ENGRAM = "8b6a7d18e52cacff9e79c01a86e99e0ff992b04e5deb8fd2458171f00807d603"
MODEL = "84a7c22b1c47fa09ef8c6d24c3f834adc0b3562082ae6a0885cf2a16d0b40377"
AUX_CAPTURE = "a4e746217ce811043d3647825fd72de8c21d1c2f92451dda0caddc2d85b5e19e"


def pinned_text(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected source preimage: {path.name}")
    return raw.decode()


def replace_once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"Expected one source anchor: {old.strip()[:100]}")
    return code.replace(old, new, 1)


def render_engram(code):
    code = replace_once(
        code, "        prefetched: torch.Tensor | None = None,\n",
        "        prefetched: torch.Tensor | None = None,\n        reuse_hidden: bool = False,\n",
    )
    code = replace_once(
        code, "            output = torch.empty_like(hidden_states)\n",
        """            reuse_buffer = reuse_hidden and hidden_states.is_contiguous() and not torch.is_grad_enabled()
            output = hidden_states if reuse_buffer else torch.empty_like(hidden_states)
            if reuse_buffer and not getattr(self, "_logged_eager_gate_reuse", False):
                print(f"TASK18_PR3011_ENGRAM_GATE_REUSED rows={num_tokens} chunk={chunk}", flush=True)
                self._logged_eager_gate_reuse = True
""",
    )
    return code


def render_model(code):
    code = replace_once(
        code, "        engram_rows: torch.Tensor | None = None,\n",
        "        engram_rows: torch.Tensor | None = None,\n        *,\n        reuse_engram_hidden: bool = False,\n",
    )
    code = replace_once(
        code, "                prefetched=engram_rows,\n",
        "                prefetched=engram_rows,\n                reuse_hidden=reuse_engram_hidden,\n",
    )
    code = replace_once(
        code,
        "                    hidden, pre_mix = layer(*layer_args, engram_rows=engram_rows)\n"
        "                else:\n"
        "                    hidden, pre_mix = layer(*layer_args)\n",
        """                    hidden, pre_mix = layer(*layer_args, engram_rows=engram_rows, reuse_engram_hidden=True)
                else:
                    # Layer input capture copies into a distinct auxiliary buffer.
                    hidden, pre_mix = layer(*layer_args, reuse_engram_hidden=True)
""",
    )
    return code


def prepare(source_model, source_engram, capture, output):
    pinned_text(capture, AUX_CAPTURE)
    model = render_model(pinned_text(source_model, MODEL))
    engram = render_engram(pinned_text(source_engram, ENGRAM))
    for name, code in (("deepseek_v41.py", model), ("deepseek_v41_engram.py", engram)):
        compile(code, name, "exec")
        with (output / name).open("x") as stream:
            stream.write(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source_model", "source_engram", "capture", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.source_model, args.source_engram, args.capture, args.output)
