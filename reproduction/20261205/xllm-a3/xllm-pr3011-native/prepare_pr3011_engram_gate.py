"""Bound the eager Engram gate workspace in the frozen xLLM PR 3011 source."""

import argparse
from hashlib import sha256
from pathlib import Path


BASE_SHA256 = "de9f867706ac47b6912bf6ccaff88247124095d44afd050b6d2d6c58f10c8c58"


def replace_once(code, anchor, replacement):
    if code.count(anchor) != 1:
        raise ValueError(f"Unexpected source anchor: {anchor!r}")
    return code.replace(anchor, replacement, 1)


def prepare(source, target):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected PR 3011 Engram source")
    code = raw.decode()
    init = "        self._staged_rows: torch.Tensor | None = None\n"
    code = replace_once(code, init, init + '''        self.eager_gate_rows = int(os.environ.get("XLLM_ENGRAM_EAGER_GATE_ROWS", "0"))
        if self.eager_gate_rows < 0:
            raise ValueError("XLLM_ENGRAM_EAGER_GATE_ROWS must be nonnegative")
''')
    gate = "        num_tokens, hc_mult, dim = hidden_states.shape\n        hidden = hidden_states.float()\n"
    bounded = '''        num_tokens = hidden_states.size(0)
        chunk = self.eager_gate_rows
        if 0 < chunk < num_tokens and not in_acl_graph():
            # Layer norm and gate reductions operate on each token independently.
            output = torch.empty_like(hidden_states)
            mask = None if token_mask is None else token_mask.reshape(-1).expand(num_tokens)
            for start in range(0, num_tokens, chunk):
                tile = slice(start, start + chunk)
                local_mask = None if mask is None else mask[tile]
                output[tile].copy_(self._apply_gate(hidden_states[tile], kv[tile], local_mask))
            if not getattr(self, "_logged_eager_gate_chunk", False):
                print(f"TASK18_PR3011_ENGRAM_GATE_TILED rows={num_tokens} chunk={chunk}", flush=True)
                self._logged_eager_gate_chunk = True
            return output
        return self._apply_gate(hidden_states, kv, token_mask)

    def _apply_gate(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        token_mask: torch.Tensor | None,
    ) -> torch.Tensor:
'''
    code = replace_once(code, gate, bounded + gate)
    compile(code, str(target), "exec")
    with target.open("x", encoding="utf-8") as output:
        output.write(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
