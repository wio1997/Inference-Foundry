"""Prepare an eager-only MegaMoE capacity experiment for the pinned #3011 engine."""

import argparse
from hashlib import sha256
from pathlib import Path


MODEL_SHA256 = "53956c76c5e93b0f74e8bd227469a7a06196a8d0e0ff06e44d1623106125368f"


def prepare(source):
    original = source.read_bytes()
    if sha256(original).hexdigest() != MODEL_SHA256:
        raise ValueError("Unexpected xLLM #3011 target source")
    code = original.decode()
    replacements = {
        "        self.max_tokens_per_rank = min(cfg.mega_moe_num_max_tokens_per_rank, MEGA_MOE_MAX_TOKENS)\n":
            "        self.max_tokens_per_rank = min(cfg.mega_moe_num_max_tokens_per_rank, MEGA_MOE_MAX_TOKENS)\n"
            "        self._report_eager_capacity = layer_id == 0\n",
        "        rows = min(layout.dispatch_tokens, self.max_tokens_per_rank)\n":
            "        capacity = self.max_tokens_per_rank if graph else min(self.max_tokens_per_rank, 2048)\n"
            "        rows = min(layout.dispatch_tokens, capacity)\n"
            "        if not graph and self._report_eager_capacity and layout.dispatch_tokens >= 1024:\n"
            "            logger.info(f'TASK18_EAGER_MEGA_MOE dispatch_rows={layout.dispatch_tokens} '\n"
            "                        f'call_rows={rows} capacity={capacity}')\n"
            "            self._report_eager_capacity = False\n",
        "                num_max_tokens_per_rank=self.max_tokens_per_rank,\n":
            "                num_max_tokens_per_rank=capacity,\n",
    }
    for anchor, value in replacements.items():
        if code.count(anchor) != 1:
            raise ValueError(f"Unexpected #3011 target anchor: {anchor.strip()}")
        code = code.replace(anchor, value)
    compile(code, str(source), "exec")
    return code


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    model = prepare(args.source)
    with args.output.open("x") as file:
        file.write(model)
