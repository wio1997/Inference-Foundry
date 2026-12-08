#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
smoke=$(realpath -- "$2")
pool=$(realpath -- "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$4")
recipe=$(realpath -- "$5")
previous=${6:-}
profiles=("${@:7}")
if ((${#profiles[@]} == 0)); then
    profiles=(262144)
fi
declare -A profile_seen=()
for profile in "${profiles[@]}"; do
    case "$profile" in
        32768|65536|131072|262144) ;;
        *) exit 64 ;;
    esac
    [[ -z ${profile_seen[$profile]+seen} ]] || exit 64
    profile_seen[$profile]=1
done
mapfile -t profiles < <(printf '%s\n' "${profiles[@]}" | sort -n)
cd "$stage"
exec {guard}>formal.lock
flock -n "$guard"
name=$(cat name)
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
finish() {
    local status=$?
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 40 "$name" >/dev/null 2>&1 || true
        docker logs "$name" >docker.log 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
    printf '%s\n' "$status" >formal.exit.next
    mv -- formal.exit.next formal.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
printf 'waiting-model-smoke\n' >formal.phase
deadline=$((SECONDS + 14400))
pid=$(cat "$smoke/smoke.pid")
until [[ -s "$smoke/smoke.exit" ]]; do
    kill -0 "$pid"
    ((SECONDS < deadline)) || exit 75
    sleep 20
done
[[ $(cat "$smoke/smoke.exit") == 0 && -s "$smoke/bounded-prefill.log" ]]
python3 -B - "$smoke/launch-review.json" launch-review.json <<'PY'
from pathlib import Path
import hashlib
import json
import sys

smoke, formal = (json.loads(Path(path).read_bytes()) for path in sys.argv[1:])
assert smoke['base_launch_sha256'] == formal['baseline_launch_sha256']
for name, expected in smoke['overlay_sha256'].items():
    assert hashlib.sha256((Path('overlay') / name).read_bytes()).hexdigest() == expected
PY

if [[ -n "$previous" ]]; then
    previous=$(realpath -- "$previous")
    printf 'waiting-previous-formal\n' >formal.phase
    deadline=$((SECONDS + 14400))
    pid=$(cat "$previous/formal.pid")
    until [[ -s "$previous/formal.exit" ]]; do
        kill -0 "$pid"
        ((SECONDS < deadline)) || exit 75
        sleep 20
    done
    python3 -B - "$previous" <<'PY' >compile-seed.json
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import sys

old = Path(sys.argv[1]).resolve(strict=True)
new = Path.cwd()
before, after = (json.loads((root / 'launch-review.json').read_text()) for root in (old, new))
for key in ('baseline_launch_sha256', 'input_manifest_sha256', 'measured_source_manifest_sha256'):
    if before[key] != after[key]:
        raise ValueError('The previous benchmark used different serving input assets')
for file in (new / 'overlay').iterdir():
    if file.read_bytes() != (old / 'overlay' / file.name).read_bytes():
        raise ValueError(f'The replay overlay changed: {file.name}')

def cache(root):
    value, = [arg.split('=', 1)[1] for arg in shlex.split((root / 'launch.sh').read_text())
              if arg.startswith('TRITON_CACHE_DIR=')]
    return Path(value).relative_to('/task')

relative = cache(old)
if relative != cache(new):
    raise ValueError('The Triton cache path changed inside the two containers')
source = (old / 'runtime' / relative).resolve(strict=True)
target = (new / 'runtime' / relative).resolve(strict=True)
source.relative_to(old / 'runtime')
target.relative_to(new / 'runtime')
copied = {}
for file in sorted(source.rglob('*')):
    if file.is_symlink():
        raise ValueError('The previous Triton cache contained a symlink')
    if not file.is_file() or file.suffix in ('.lock', '.tmp'):
        continue
    name = file.relative_to(source)
    destination = target / name
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists() and destination.read_bytes() != file.read_bytes():
        raise ValueError(f'Different compiled input already staged: {name}')
    shutil.copy2(file, destination)
    copied[str(name)] = hashlib.sha256(destination.read_bytes()).hexdigest()
print(json.dumps({'files_sha256': copied, 'device_binaries': sum(p.endswith('.npubin') for p in copied)}, indent=2))
PY
fi

runtime="$stage/runtime"
model=$(cat model.path)
python3 -B "$runtime/run_benchmark.py" --engine sglang --runtime-root "$runtime" \
    --model-path "$model" --profiles "${profiles[@]}" >aisbench-command-plan.json
printf 'acquiring-full-node\n' >formal.phase
source ./acquire_910c_node.sh
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$stage/npu-before.txt" 7200
[[ -z $(ss -Hl 'sport = :18167') ]]
log="$runtime/baseline/sglang/server.log"
[[ ! -e "$log" ]]
bash launch.sh >"$log" 2>&1 &
launcher=$!
printf 'starting-formal-service\n' >formal.phase
deadline=$((SECONDS + 3600))
until curl --fail --silent --noproxy '*' --max-time 8 http://127.0.0.1:18167/health >health.txt; do
    kill -0 "$launcher" && ((SECONDS < deadline)) || exit 76
    sleep 15
done
python3 -B "$recipe/check_ready.py" --engine sglang --container "$name" >ready.json
if [[ -s provider-check.json ]]; then
    python3 -B verify_sglang_fuseep_mapped.py "$name" provider-check.json 5 >provider-mapped.json
fi
printf 'cold-%s-aisbench\n' "${profiles[*]}" >formal.phase
timeout --kill-after=40 4500 python3 -B "$runtime/run_benchmark.py" --engine sglang \
    --runtime-root "$runtime" --model-path "$model" --server-container "$name" \
    --benchmark-lock "$stage/aisbench.lock" --profiles "${profiles[@]}" --execute >aisbench.log 2>&1
for profile in "${profiles[@]}"; do
    printf '%sk-fixed-answers\n' "$((profile / 1024))" >formal.phase
    receipt="fixed-answer-$profile.json"
    timeout --kill-after=20 1500 docker exec -i -e no_proxy=127.0.0.1,localhost "$name" \
        python3 -B - a3-bounded-replay --input-tokens "$profile" --url http://127.0.0.1:18167/v1/completions \
        <probe_deepinfer_head32_quality.py >"$receipt.next"
    mv -- "$receipt.next" "$receipt"
    python3 -B - "$receipt" "$profile" <<'PY'
import json
from pathlib import Path
import sys

result = json.loads(Path(sys.argv[1]).read_bytes())
assert result["input_tokens"] == int(sys.argv[2])
assert len(result["cases"]) == 16 and len(result["short_controls"]) == 2
assert all(row["exact_rendered_answer"] for group in ("cases", "short_controls") for row in result[group])
PY
done
