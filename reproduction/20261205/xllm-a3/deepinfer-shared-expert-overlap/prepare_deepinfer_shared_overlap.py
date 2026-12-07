"""Stage the 910C W8A8 shared expert's input projection on a separate stream."""

import argparse
from hashlib import sha256
from pathlib import Path


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError("Could not uniquely locate the shared-expert integration point")
    return source.replace(before, after, 1)


def prepare(raw, expected):
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Source digest differs from the reviewed DeepInfer MLP")
    text = raw.decode()
    if "\nimport os\n" not in text:
        text = replace_once(text, "import math\n", "import math\nimport os\n")
    text = replace_once(text, "from functools import partial\n", "from functools import lru_cache, partial\n")
    text = replace_once(text, "def _transfer_community_bf16_weight",
                        """@lru_cache(maxsize=None)
def _shared_overlap_stream(device: torch.device):
    return torch.npu.Stream(device=device)


def _transfer_community_bf16_weight""")
    text = replace_once(text, "        if not self.use_w4a8 and not self.use_w8a8",
                        """        self.shared_overlap_stream = None
        if (PLATFORM.is_ascend_910c and self.use_w8a8 and self.has_shared
                and os.environ.get("DEEPINFER_TASK18_SHARED_DECODE_OVERLAP") == "1"):
            self.shared_overlap_stream = _shared_overlap_stream(self.gate_up_proj_weight.device)

        if not self.use_w4a8 and not self.use_w8a8""")
    text = replace_once(text, """        hidden_states = self.shared_gate_up_proj(hidden_states)
        if PLATFORM.is_ascend_910c:""",
                        """        down_input = self._shared_activation(hidden_states)
        return self.shared_down_proj(down_input, out_acc=out_acc)

    def _shared_activation(self, hidden_states):
        hidden_states = self.shared_gate_up_proj(hidden_states)
        if PLATFORM.is_ascend_910c:""")
    text = replace_once(text, "        return self.shared_down_proj(down_in_hidden, out_acc=out_acc)",
                        "        return down_in_hidden")
    text = replace_once(text, """        topk_idx, topk_weights = self.gate_forward(hidden_states_bf16, input_metadata)

        if self.use_community_moe:""",
                        """        side = self.shared_overlap_stream
        shared_down_input = None
        if side is not None and self.use_community_moe and not input_metadata.is_prompt:
            assert isinstance(hidden_states, torch.Tensor)
            main = torch.npu.current_stream(hidden_states.device)
            side.wait_stream(main)
            with torch.npu.stream(side):
                hidden_states.record_stream(side)
                shared_down_input = self._shared_activation(hidden_states)

        topk_idx, topk_weights = self.gate_forward(hidden_states_bf16, input_metadata)

        if self.use_community_moe:""")
    text = replace_once(text, "            self.shared_forward(hidden_states, out_acc=out)\n            return out",
                        """            if shared_down_input is None:
                self.shared_forward(hidden_states, out_acc=out)
            else:
                main.wait_stream(side)
                shared_down_input.record_stream(main)
                self.shared_down_proj(shared_down_input, out_acc=out)
            return out""")
    compile(text, "mlp.py", "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args()
    text = prepare(args.source.read_bytes(), args.source_sha256)
    with args.destination.open("x") as output:
        output.write(text)
