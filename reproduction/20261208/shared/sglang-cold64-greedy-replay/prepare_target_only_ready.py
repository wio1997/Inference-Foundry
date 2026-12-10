"""Keep the normal model readiness check while expecting speculation disabled."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copytree


BASE = "9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70"
OLD = '''"max_running_requests": 16, "speculative_dspark_block_size": 4,
                    "speculative_num_draft_tokens": 5, "kv_cache_dtype": "bfloat16", "speculative_algorithm": "DSPARK",'''
NEW = '''"max_running_requests": 16, "speculative_dspark_block_size": None,
                    "speculative_num_draft_tokens": None, "kv_cache_dtype": "bfloat16", "speculative_algorithm": None,'''


def prepare(recipe, destination):
    raw = (recipe / "check_ready.py").read_bytes()
    assert sha256(raw).hexdigest() == BASE
    text = raw.decode()
    assert text.count(OLD) == 1
    copytree(recipe / "deployment", destination / "deployment")
    check = destination / "check_ready.py"
    source = text.replace(OLD, NEW, 1)
    compile(source, str(check), "exec")
    check.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.recipe, args.destination)
