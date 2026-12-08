"""Retain the cold SWA replay launcher and bind the fair-budget engine."""

import argparse
from hashlib import sha256
from pathlib import Path
import re


RUNNER = "da1541ee132b060802b4443914f85ec18b5378d8b092d86439eba82b80a54a2b"
ENGINE = "74830667358e2562b98ae571c772f20c924ab0f41823db03571e2510cb869e4c"
MODEL = "c23f847d66c99046bb74fa96e4438c73fd2902faf91e805e8ab7a85af5042c56"


def once(code, marker, new):
    if code.count(marker) != 1:
        raise ValueError(f"Unexpected retained anchor: {marker.strip()}")
    return code.replace(marker, new, 1)


def prepare(source, destination, previous_model, candidate_model, *, engine_sha256=ENGINE):
    if not re.fullmatch("[0-9a-f]{64}", engine_sha256):
        raise ValueError("Expected a complete candidate engine digest")
    prior = previous_model.read_bytes()
    if sha256(prior).hexdigest() != MODEL:
        raise ValueError("Expected the benchmarked 128-row model with owned Engram reuse")
    anchor = "capacity = self.max_tokens_per_rank if graph else min(self.max_tokens_per_rank, 128)"
    code = once(prior.decode(), anchor, anchor.replace(", 128)", ", 256)"))
    compile(code, candidate_model.name, "exec")
    with candidate_model.open("x") as out:
        out.write(code)

    raw = source.read_bytes()
    if sha256(raw).hexdigest() != RUNNER:
        raise ValueError("The benchmarked runtime SWA launcher changed")
    entry = "python_overlays=()\n"
    marker = """scheduler_engine="$pr3011_run_stage/xllm"
[[ "$runtime_profile" == pr3011 && -n "$pr3011_run_stage" && -x "$scheduler_engine" ]]
[[ $(sha256sum "$scheduler_engine" | cut -d ' ' -f 1) == """ + engine_sha256 + """ ]]
[[ $(sha256sum "$package/xllm/xllm" | cut -d ' ' -f 1) == 19105e29463a5cf698fc2b0e781b1fc27fa92e4cd9bc7ff36cbcd759f7e48cda ]]
python_overlays+=(-v "$scheduler_engine:$package/xllm/xllm:ro" -e XLLM_COLOCATED_DP_PREFILL_BUDGET=1)
"""
    launcher = once(raw.decode(), entry, entry + marker)
    entry = 'mv -- "$run/models.json.next" "$run/models.json"\n'
    witness = r"""scheduler_actual=$(docker exec "$name" sha256sum "$package/xllm/xllm" | cut -d ' ' -f 1)
[[ "$scheduler_actual" == """ + engine_sha256 + r""" ]]
printf '%s\n' "$scheduler_actual" >"$run/colocated-prefill-engine.sha256"
"""
    launcher = once(launcher, entry, entry + witness)
    with destination.open("x") as out:
        out.write(launcher)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "destination", "previous_model", "candidate_model"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--engine-sha256", default=ENGINE)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.previous_model, args.candidate_model, engine_sha256=args.engine_sha256)
