"""Bind the cold32K readiness check to the exact TP8 × DP2 trial."""

import argparse
import hashlib
import json
from pathlib import Path


CHECKER_SHA = "9f4a6bb95b3467013a7fb2cad382d37476d5d5860f242d43b85202c7d9085c70"
RUNNER_SHA = "7cccac2edad1a761f476fa84b537e5623db262df0cd63e11cd83dd6586b546a9"
BENCHMARK_SHA = "f8655d680ba0ed7f9f9fb1b42b47b0bdabf428dfbeb1cce999205b320d682ac2"
DP_MISMATCH = "AssertionError: ('attn_dp_size', 4, 2)"
BENCHMARK_CHECKS = (
    ("cfg['attn_dp_size']==4", "cfg['attn_dp_size']==2"),
    ("cfg['chunked_prefill_size']==8192", "cfg['chunked_prefill_size']==16384"),
    ("assert len(loads)==4 and", "assert len(loads)==2 and"),
)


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
    stage = 'python3 -B stage_sglang_dp2_with_qli.py "$control" "$stage" >topology-launch-review.json'
    text = replace_once(
        text,
        stage,
        stage + '\npython3 -B prepare_dp2_readiness_retry.py benchmark "$stage" "$job/topology-launch-review.json"',
    )
    destination.write_text(replace_once(
        text,
        '"$control/peer-support/recipe" "" 32768',
        '"$job/dp2-ready-recipe" "" 32768',
    ))


def prepare_benchmark(stage, review_path):
    relative = "runtime/run_benchmark.py"
    source = stage / relative
    review = json.loads(review_path.read_bytes())
    manifest = stage / "inputs.sha256"
    entries = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    if (review["intended_change"] != {"attention_dp": [4, 2], "attention_tp": [4, 8]}
            or review["full_qli_rows_required_for_parity"] != 16384
            or review["qli_sources"]["run_benchmark.py"] != BENCHMARK_SHA
            or entries[relative] != BENCHMARK_SHA):
        raise ValueError("Unexpected prepared topology or benchmark provenance")
    text = read_pinned(source, BENCHMARK_SHA)
    for before, after in BENCHMARK_CHECKS:
        text = replace_once(text, before, after)
    compile(text, str(source), "exec")
    source.write_text(text)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    entries[relative] = digest
    manifest.write_text("".join(f"{entries[path]}  {path}\n" for path in sorted(entries)))
    review["qli_sources"]["run_benchmark.py"] = digest
    review["effective_benchmark_geometry"] = {"attention_dp": 2, "prefill_chunk_rows": 16384, "idle_dp_endpoints": 2}
    review_path.write_text(json.dumps(review, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    handlers = {"recipe": prepare_recipe, "runner": prepare_runner, "benchmark": prepare_benchmark}
    parser.add_argument("kind", choices=handlers)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    handlers[args.kind](args.source.resolve(strict=True), args.destination.resolve())
