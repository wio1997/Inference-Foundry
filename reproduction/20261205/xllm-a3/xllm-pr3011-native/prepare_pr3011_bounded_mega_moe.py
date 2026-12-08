"""Combine the verified xLLM replay tiling with bounded eager MegaMoE calls."""

import argparse
from pathlib import Path

from prepare_pr3011_hc_post_reuse import prepare_model, replace_once


def render(source, capacity):
    code = prepare_model(source, replay_pre_tiles=True)
    anchor = "        self.max_tokens_per_rank = min(cfg.mega_moe_num_max_tokens_per_rank, MEGA_MOE_MAX_TOKENS)\n"
    code = replace_once(code, anchor, anchor + "        self._report_eager_capacity = layer_id == 0\n")
    anchor = "        rows = min(layout.dispatch_tokens, self.max_tokens_per_rank)\n"
    code = replace_once(code, anchor,
        f"        capacity = self.max_tokens_per_rank if graph else min(self.max_tokens_per_rank, {capacity})\n"
        "        rows = min(layout.dispatch_tokens, capacity)\n"
        "        if not graph and self._report_eager_capacity and layout.dispatch_tokens >= 1024:\n"
        "            logger.info(f'TASK18_EAGER_MEGA_MOE dispatch_rows={layout.dispatch_tokens} '\n"
        "                        f'call_rows={rows} capacity={capacity}')\n"
        "            self._report_eager_capacity = False\n")
    anchor = "                num_max_tokens_per_rank=self.max_tokens_per_rank,\n"
    code = replace_once(code, anchor, "                num_max_tokens_per_rank=capacity,\n")
    compile(code, source.name, "exec")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--eager-rows", type=int, choices=(256, 512, 1024, 2048), default=512)
    args = parser.parse_args()
    with args.destination.open("x") as output:
        output.write(render(args.source, args.eager_rows))
