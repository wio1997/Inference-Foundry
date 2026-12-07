"""Use the measured packed launcher with one verified native scheduler overlay."""

import argparse
import hashlib
from pathlib import Path


def replace(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"Expected one launcher anchor: {anchor.strip()}")
    return source.replace(anchor, replacement, 1)


def compose(source):
    setup = '''mixed_bundle=$(realpath -- "$TASK18_DEEPINFER_MIXED_BUNDLE")
[[ "$mixed_bundle" == "$root"/log/deepinfer-mixed-budget-runtime.* ]]
(cd "$mixed_bundle" && sha256sum --check --quiet SHA256SUMS)
[[ $(cat "$mixed_bundle/build.exit") == 0 ]]
[[ "$TASK18_DEEPINFER_MIXED_BUDGET" =~ ^(0|4096)$ ]]
[[ "$mode" == formal ]]
native=_so/ascend-910c-cann9.2-aarch64/_C.cpython-312-aarch64-linux-gnu.so
mixed_mount=(-e "DEEPINFER_MIXED_PREFILL_MAX_TOKENS=$TASK18_DEEPINFER_MIXED_BUDGET"
  -e DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=1
  -v "$mixed_bundle/_C.cpython-312-aarch64-linux-gnu.so:/deepinfer-source/deepinfer/$native:ro"
  -v "$mixed_bundle/config.py:/deepinfer-source/deepinfer/config.py:ro"
  -v "$mixed_bundle/environ.py:/deepinfer-source/deepinfer/environ.py:ro")
'''
    source = replace(source, '\nprefill_overlay=', '\n' + setup + '\nprefill_overlay=')
    source = replace(source, 'test -s "$benchmark_runner"',
                     'run_pointer="$launcher_dir/arm-$TASK18_DEEPINFER_MIXED_BUDGET.path"\n'
                     'test -s "$benchmark_runner"')
    previous = '"${prefill_mount[@]}" "${packed_mount[@]}" "${forward_mount[@]}" "${yoco_env[@]}"'
    source = replace(source, previous, previous + ' "${mixed_mount[@]}"')
    witness = '''    python3 -c "import hashlib, json; from pathlib import Path; import torch; from deepinfer import _C, envs; p=Path(_C.__file__); print(json.dumps(dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(), mixed_prefill_max_tokens=envs.DEEPINFER_MIXED_PREFILL_MAX_TOKENS, prefill_any_attempt_interval=envs.DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL)))" >/run-task/mixed-budget-runtime.json
'''
    return replace(source, '    exec python3 -u /benchmark-adapter/', witness + '    exec python3 -u /benchmark-adapter/')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.baseline.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "078322f06936fc19d0c9bdc6d457d2445e7ff26b5ce9bdfa1b531fba8518002e":
        raise ValueError("Expected the measured packed launcher")
    with args.output.open("x") as output:
        output.write(compose(raw.decode()))
