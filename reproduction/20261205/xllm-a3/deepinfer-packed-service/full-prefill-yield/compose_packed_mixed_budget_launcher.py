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
[[ "$mixed_bundle" == "$root"/log/deepinfer-full-prefill-yield.*/bundle ]]
(cd "$mixed_bundle" && sha256sum --check --quiet SHA256SUMS)
[[ $(cat "$mixed_bundle/build.exit") == 0 ]]
[[ "$TASK18_DEEPINFER_MIXED_BUDGET" == 0 || "$TASK18_DEEPINFER_MIXED_BUDGET" == 8192 ]]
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
    source = replace(source, '    exec python3 -u /benchmark-adapter/', witness + '    exec python3 -u /benchmark-adapter/')
    source = replace(source, 'python3 "$benchmark_runner" --task-root', 'benchmark_status=0\npython3 "$benchmark_runner" --task-root')
    return replace(source, '  --phase-seconds "$phase_seconds" "${profile_args[@]}"\n', '''  --phase-seconds "$phase_seconds" "${profile_args[@]}" || benchmark_status=$?
if [[ -s "$out/aisbench/formal_131072_validated.json" ]]; then
  docker exec -i -e no_proxy=127.0.0.1,localhost "$name" python3 -B - packed-swa-metadata --input-tokens 131072 \\
    --url http://127.0.0.1:18538/v1/completions < "$launcher_dir/probe_deepinfer_head32_quality.py" >"$out/quality.json.next"
  mv -- "$out/quality.json.next" "$out/quality.json"
fi
exit "$benchmark_status"
''')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.baseline.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "1e352ca05b0f423c5e888be29c6119c0922b696e87787cd945708aa917c55352":
        raise ValueError("Expected the retained 128K packed launcher")
    with args.output.open("x") as output:
        output.write(compose(raw.decode()))
