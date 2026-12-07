#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
verified=$(realpath -- "$2")
formal_tools=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
stage=$(cd "$(dirname -- "$0")" && pwd)
cd "$stage"
[[ "$stage" == "$root/log/sglang-qli-geometry.workspace-off."* ]]
test "$(cat "$verified/group-guard.exit")" = 0
test "$(cat "$formal_tools/pair.exit")" = 0
exec {guard}>workspace-off.lock
flock -n "$guard"
finish() { local status=$?; printf '%s\n' "$status" >workspace-off.exit.next; mv -- workspace-off.exit.next workspace-off.exit; }
trap finish EXIT
trap 'exit 143' TERM

old=$(realpath -- "$(cat "$verified/runtime.path")")
[[ "$old" == "$root/sglang-diagnostic-inputs/two-donor-runtime.selected-group."* ]]
runtime=$(mktemp -d "$root/sglang-diagnostic-inputs/two-donor-runtime.workspace-off.XXXXXX")
printf '%s\n' "$runtime" >runtime.path
(cd "$old" && ionice -c 3 nice -n 15 tar --exclude='mixed-trace.*' --exclude='__pycache__' \
     --exclude='combined_qli_validation' --exclude='results' --exclude='client-tmp' -cf - .) |
    tar --no-same-owner --no-same-permissions -C "$runtime" -xf -
mkdir "$runtime/combined_qli_validation"
for file in qli_local_preparation.py qli_query_parallel.py qli_virtual_pages.py sglang_qli_restore_virtual_indices.py run_sglang_mixed_trace.sh run_sglang_mixed_trace_load.py; do
    cp "$verified/$file" .
done
python3 - "$old" "$runtime" <<'PY'
import json,sys
from pathlib import Path
old, runtime = map(Path, sys.argv[1:])
path=runtime/"fusion-launch-argv.json"
argv=json.loads(path.read_text())
flag="SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=1"
assert argv.count(flag)==1 and "SGLANG_QLI_VIRTUAL_GROUP_FALLBACK=1" in argv
argv=[a.replace(str(old),str(runtime)) for a in argv]
argv[argv.index(flag)]="SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=0"
path.write_text(json.dumps(argv,indent=2)+"\n")
PY
export TASK18_SGLANG_TRACE_ROOT="$root" TASK18_SGLANG_QLI_VIRTUAL_OVERLAY="$stage"
export TASK18_LEGACY_NPU_LOCK_DIR="$legacy" TASK18_SGLANG_TRACE_DEVICE_WAIT_SECONDS=3600
trace_tools="$root/sglang-diagnostic-inputs/trace-tools"
TASK18_SGLANG_TRACE_DRY_RUN=1 bash ./run_sglang_mixed_trace.sh "$runtime" "$pool" "$trace_tools" 262144 isolated
dry=$(cat artifact.path)
grep -q 'SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=0' "$dry/launch.sh"
grep -q 'SGLANG_QLI_VIRTUAL_PAGES_VERIFY=1' "$dry/launch.sh"
test ! -s "$dry/container.id"
cp artifact.path verified-launch.path

rc=0
timeout --kill-after=45 8400 bash ./run_sglang_mixed_trace.sh "$runtime" "$pool" "$trace_tools" 262144 isolated \
    >strict-verification.log 2>&1 || rc=$?
printf '%s\n' "$rc" >strict-verification.exit
[[ "$rc" == 0 ]] || exit "$rc"
validated=$(cat artifact.path)
test -s "$validated/client/wave.json"
pair=$(mktemp -d "$root/log/sglang-workspace-off-qli-formal-pair.XXXXXX")
printf '%s\n' "$pair" >formal-pair.path
cp "$formal_tools"/{acquire_910c_node.sh,prepare_sglang_qli_formal_pair.py,run_sglang_qli_formal_pair.sh} "$pair/"
ionice -c 3 nice -n 15 python3 -B "$pair/prepare_sglang_qli_formal_pair.py" "$runtime" "$stage" "$validated/client/wave.json" "$pair" >"$pair/preflight.json"
(
    cd "$pair"
    for arm in original selected-group; do
        grep -q 'SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=0' "$arm/launch.sh"
        test -z "$(ls -A "$(cat "$arm/runtime.path")/combined_qli_validation")"
    done
    sha256sum original/launch.sh selected-group/launch.sh original/runtime.path selected-group/runtime.path \
        model.path preflight.json acquire_910c_node.sh run_sglang_qli_formal_pair.sh >preparation.sha256
)
recipe="$root/foundry-reference-verified/reproduction/20261128/width4-steady"
timeout --kill-after=50 19000 bash "$pair/run_sglang_qli_formal_pair.sh" "$pair" "$pool" "$legacy" "$recipe"
