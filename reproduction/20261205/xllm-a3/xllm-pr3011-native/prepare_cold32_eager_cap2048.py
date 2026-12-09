"""Limit xLLM's eager MegaMoE dispatch without changing its graph execution."""

import argparse
from hashlib import sha256
from pathlib import Path


MODEL_SHA256 = "53956c76c5e93b0f74e8bd227469a7a06196a8d0e0ff06e44d1623106125368f"


def prepare(source: Path) -> str:
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != MODEL_SHA256:
        raise ValueError("Expected the model source from the qualified cold 32K build")
    code = raw.decode()
    old_rows = "        rows = min(layout.dispatch_tokens, self.max_tokens_per_rank)\n"
    old_init = "        self.max_tokens_per_rank = min(cfg.mega_moe_num_max_tokens_per_rank, MEGA_MOE_MAX_TOKENS)\n"
    if code.count(old_rows) != 1 or code.count(old_init) != 1:
        raise ValueError("Expected one eager launch boundary")
    code = code.replace(old_init, old_init + "        self._task18_log_eager_capacity = layer_id == 0\n", 1)
    code = code.replace(old_rows, """        capacity = self.max_tokens_per_rank if graph else min(self.max_tokens_per_rank, 2048)
        rows = min(layout.dispatch_tokens, capacity)
        if not graph and self._task18_log_eager_capacity and layout.dispatch_tokens > rows:
            logger.info(f"TASK18_EAGER_MEGA_MOE dispatch_rows={layout.dispatch_tokens} call_rows={rows}")
            self._task18_log_eager_capacity = False
""", 1)
    compile(code, source.name, "exec")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    revised = prepare(args.source)
    with args.output.open("x") as stream:
        stream.write(revised)
