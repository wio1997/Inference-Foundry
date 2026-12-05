#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
work="$root/deepinfer-pr285"
image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
lock="$root/deepinfer-pr285-python-wheels.tsv"
cache=${1:-}
if [[ -n "$cache" ]]; then
  cache=$(realpath -- "$cache")
  [[ "$cache" == "$work/python-wheels."* ]]
fi

staging=$(mktemp -d "$work/python-deps.XXXXXX")
assets=$(mktemp -d "$work/python-wheels.XXXXXX")
downloads=()
while IFS=$'\t' read -r package version wheel digest size url; do
  [[ "$wheel" =~ ^[a-zA-Z0-9_.+-]+\.whl$ && "$digest" =~ ^[a-f0-9]{64}$ && "$size" =~ ^[0-9]+$ ]]
  [[ "$url" == https://files.pythonhosted.org/packages/*/"$wheel" ]]
  (
    mirror="https://pypi.tuna.tsinghua.edu.cn${url#https://files.pythonhosted.org}"
    if [[ -n "$cache" && -f "$cache/$wheel" ]] &&
       printf '%s  %s\n' "$digest" "$cache/$wheel" | sha256sum -c --status; then
      cp --reflink=auto -- "$cache/$wheel" "$assets/$wheel"
    else
      if ! curl --http1.1 --fail --silent --show-error --location --retry 1 --connect-timeout 8 --max-time 100 \
           "$mirror" -o "$assets/$wheel"; then
        curl --http1.1 --fail --silent --show-error --location --retry 1 --connect-timeout 8 --max-time 80 \
          "$url" -o "$assets/$wheel"
      fi
    fi
    [[ $(stat -c %s "$assets/$wheel") == "$size" ]]
    printf '%s  %s\n' "$digest" "$assets/$wheel" | sha256sum -c
  ) &
  downloads+=("$!")
done < "$lock"
[[ ${#downloads[@]} == 9 ]]
for download in "${downloads[@]}"; do wait "$download"; done
cp -- "$lock" "$assets/wheels.tsv"

docker run -i --rm --runtime runc --network none --cpus 1 --memory 3g --label task=TASK-18 \
  --security-opt seccomp=unconfined -e PIP_DISABLE_PIP_VERSION_CHECK=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -v "$assets:/assets:ro" -v "$staging:/stage" -e PYTHONPATH=/stage -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 --entrypoint /bin/bash "$image" -s <<'INSTALL'
set -e
source /usr/local/Ascend/cann-9.2.1/set_env.sh
python3 -m pip install --no-index --no-deps --target /stage /assets/*.whl
python3 - <<'PY'
import importlib.metadata as metadata
from importlib.util import find_spec
import json
from pathlib import Path

expected = {row.split('\t')[0]: row.split('\t')[1] for row in Path('/assets/wheels.tsv').read_text().splitlines()}
assert all(metadata.version(name) == version for name, version in expected.items())
assert Path(find_spec('tile_kernels').origin).is_relative_to('/stage')
tilelang = find_spec('tilelang')
assert tilelang is not None and Path(tilelang.origin).is_relative_to('/stage')
import tilelang
import tile_kernels
import orjson
import posix_ipc
import tabulate

Path('/stage/install-receipt.json').write_text(json.dumps({
    'wheels': expected, 'imports_checked': ['tilelang', 'tile_kernels', 'orjson', 'posix_ipc', 'tabulate'],
    'scope': 'Task-local pinned wheels and CPU imports; device execution pending',
}, indent=2) + '\n')
PY
INSTALL
test -s "$staging/install-receipt.json"
printf '%s\n' "$staging" > "$work/python-deps-ready.txt.next"
mv -f -- "$work/python-deps-ready.txt.next" "$work/python-deps-ready.txt"
