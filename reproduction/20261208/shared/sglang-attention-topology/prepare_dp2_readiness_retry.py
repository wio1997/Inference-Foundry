"""Bind the cold32K readiness check to the exact TP8 × DP2 trial."""

import argparse
import hashlib
from pathlib import Path


CHECKER_SHA = "9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70"
RUNNER_SHA = "7cccac2edad1a761f476fa84b537e5623db262df0cd63e11cd83dd6586b546a9"
DP_MISMATCH = "AssertionError: ('attn_dp_size', 4, 2)"


def read_pinned(source, expected):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected source digest for {source.name}")
    return data.decode()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one source anchor: {before}")
    return text.replace(before, after, 1)


def prepare_recipe(source, destination):
    text = read_pinned(source / "check_ready.py", CHECKER_SHA)
    text = replace_once(
        text,
        '"attn_dp_size": 4, "chunked_prefill_size": 8192,',
        '"attn_dp_size": 2, "chunked_prefill_size": 16384,',
    )
    destination.mkdir()
    (destination / "check_ready.py").write_text(text)
    (destination / "deployment").symlink_to((source / "deployment").resolve(strict=True))


def prepare_runner(source, destination):
    text = read_pinned(source, RUNNER_SHA)
    i = text.index('[[ $(cat "$probe/trial.exit")')
    j = text.index('control=$(realpath', i)
    text = text[:i] + f'''[[ $(cat "$probe/trial.exit") == 1 ]]
grep -Fxq "{DP_MISMATCH}" "$probe/formal.log"
prior_stage=$(realpath -e -- "$(cat "$probe/candidate.path")")
[[ "$prior_stage" == "$probe/"* && $(cat "$prior_stage/formal.exit") == 1 ]]
[[ -z $(docker ps --filter "name=task18-sglang-batch-route-${{prior_stage##*.}}" --format '{{{{.Names}}}}') ]]
server="$prior_stage/runtime/baseline/sglang/server.log"
[[ $(grep -Fc 'Capture target verify NPU graph end' "$server") == 16 ]]
[[ $(grep -Fc 'Capture draft verify NPU graph end' "$server") == 16 ]]
grep -Fq 'Application startup complete.' "$server"
''' + text[j:]
    text = replace_once(
        text,
        'stage=$(mktemp -d "$job/candidate.XXXXXX")',
        '''python3 -B prepare_dp2_readiness_retry.py recipe "$control/peer-support/recipe" "$job/dp2-ready-recipe"
stage=$(mktemp -d "$job/candidate.XXXXXX")''',
    )
    destination.write_text(replace_once(
        text,
        '"$control/peer-support/recipe" "" 32768',
        '"$job/dp2-ready-recipe" "" 32768',
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("recipe", "runner"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare = prepare_recipe if args.kind == "recipe" else prepare_runner
    prepare(args.source.resolve(strict=True), args.destination.resolve())
