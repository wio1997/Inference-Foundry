"""Render a private xLLM launcher for the device-verified SWA modules."""

from hashlib import sha256
from pathlib import Path
import sys

from prepare_swa_runtime_table import SOURCES


BASE_LAUNCHER = "a32060fca716d888479c8a1772543ba4846552b1689a4ab95d26561209c62390"


def replace(code, original, replacement):
    if code.count(original) != 1:
        raise ValueError(f"Missing pinned SWA launcher anchor: {original.strip()}")
    return code.replace(original, replacement)


def render(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != BASE_LAUNCHER:
        raise ValueError("Original xLLM benchmark launcher differs from its recorded preimage")
    script = data.decode()
    anchor = "python_overlays=()\n"
    mount = """swa_target="$package/xllm_kernel/ops/attention/dsv41/_triton"
swa_overlay="$pr3011_run_stage/runtime_table"
[[ "$runtime_profile" == pr3011 && -n "$pr3011_run_stage" && -d "$swa_overlay" ]]
"""
    for name, (digest, _, _) in SOURCES.items():
        mount += (
            f'[[ $(sha256sum "$swa_target/{name}" | cut -d \' \' -f 1) == {digest} ]]\n'
            f'python_overlays+=(-v "$swa_overlay/{name}:$swa_target/{name}:ro")\n'
        )
    script = replace(script, anchor, anchor + mount)
    anchor = 'mv -- "$run/models.json.next" "$run/models.json"\n'
    verify = r"""for module in prefill_swa.py private_swa.py; do
  expected=$(sha256sum "$swa_overlay/$module" | cut -d ' ' -f 1)
  actual=$(docker exec "$name" sha256sum "$swa_target/$module" | cut -d ' ' -f 1)
  [[ "$actual" == "$expected" ]]
  printf '%s  %s\n' "$actual" "$module" >>"$run/swa-runtime-table.sha256"
done
"""
    return replace(script, anchor, anchor + verify)


if __name__ == "__main__":
    source, output = (Path(value) for value in sys.argv[1:])
    code = render(source)
    with output.open("x") as stream:
        stream.write(code)
