#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -e -- "$1")
adapter=$(realpath -e -- "$2")
baseline=$(realpath -e -- "$3")
native=$(realpath -e -- "$4")
model=$(realpath -e -- "$5")
pool=$(realpath -e -- "$6")
legacy=$(realpath -e -- "$7")
audit=$(realpath -e -- "$8")
receipt_tools=$(realpath -e -- "$9")
cd -- "$stage"
exec {guard}>trial.lock
flock -n "$guard"
[[ ! -e trial.exit && ! -e active-run.path ]]
finish() {
    local result=$?
    printf '%s\n' "$result" >trial.exit.next
    mv -f -- trial.exit.next trial.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet native-w8-prefill.sha256
printf 'waiting-for-native-adapter-device-validation\n' >trial.phase
pid=$(cat "$adapter/probe.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$adapter/probe.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$adapter/probe.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
probe_status=$(cat "$adapter/probe.exit")
[[ "$probe_status" == 0 || "$probe_status" == 124 ]] || exit 77
if [[ "$probe_status" == 124 ]]; then
    python3 -B - "$adapter" <<'PYVERIFY'
from pathlib import Path
from hashlib import sha256
import json,subprocess,sys
stage=Path(sys.argv[1])
d=json.loads((stage/"drained-ccl112-proof.json").read_bytes())
if (d["native_context_closed_ranks"]!=list(range(16))
    or d["remaining_container_processes"]!={"pt_elastic":1}
    or d["physical_npus_without_processes"]!=8
    or d["probe_stdout_sha256"]!=sha256((stage/"probe.jsonl").read_bytes()).hexdigest()):
    raise ValueError("The complete adapter evidence does not show a drained launcher")
n=f"task18-deepinfer-w8-bounded-{stage.name.rsplit('.',1)[-1]}"
if subprocess.check_output(["docker","ps","--filter",f"label=task18.run={n}","--format","{{.Names}}"],
                           text=True,timeout=15).strip():
    raise ValueError("The adapter container still has its device scope")
PYVERIFY
fi
python3 -B - "$adapter/probe.jsonl" <<'PY'
import json
from pathlib import Path
import re
import sys

text = Path(sys.argv[1]).read_text(errors="replace")
decoder = json.JSONDecoder()
rows = []
for opening in re.finditer(r'\{\s*"(?:rank|close_marker)"\s*:', text):
    try:
        value, _ = decoder.raw_decode(text, opening.start())
    except ValueError:
        continue
    rows.append(value)
ranks = list(range(16))
for width in (512, 2048, 2054):
    group = [r for r in rows if r.get("rows") == width]
    if sorted(r["rank"] for r in group) != ranks or not all(
        r.get("matched_expert_counts") and r["context_capacity"] == 2080
        and r["physical_dispatch_rows"] == 1056 and r["hccl_buffer_mib"] == 112
        and (r["ep"], r["dp"], r["cp"]) == (16, 4, 4) for r in group
    ):
        raise ValueError("Expected complete EP16 numerical receipts for all adapter probe shapes")
closed = sorted(r["rank"] for r in rows if r.get("close_marker") == "native-context-released")
if closed != ranks:
    raise ValueError("Adapter context release is missing from the probe")
PY
[[ $(cat "$baseline/pair.exit") == 0 ]] || exit 77
reference=$(realpath -e -- "$(cat "$baseline/arm-0/active-run.path")")
root=${reference%/deepinfer-pr285/*}
[[ "$reference" == "$root/deepinfer-pr285/single-run."* ]]
(cd -- "$native" && sha256sum --check --strict --quiet SHA256SUMS)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

export TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_DEEPINFER_PHYSICAL_CA_SEED="$reference" TASK18_DEEPINFER_PHYSICAL_CA_SEED_PROFILE=262144
export TASK18_DEEPINFER_VOTE_BUNDLE="$native" TASK18_DEEPINFER_SLOT_VOTE=1 TASK18_DEEPINFER_BURST_LIMIT=0
export DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964
export TASK18_DEEPINFER_PACKED_PREFILL_AUDIT=0 TASK18_DEEPINFER_RETRY_PROFILES=262144
export TASK18_DEEPINFER_DEVICE_WAIT_SECONDS=2700 TASK18_DEEPINFER_PHASE_SECONDS=1800
export TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage"
unset TASK18_DEEPINFER_SEED_RUN

printf 'running-native-adapter-memory-bounded-cold256\n' >trial.phase
bash "$stage/launch.sh" "$model" "$pool" formal >formal.log 2>&1
run=$(realpath -e -- "$(cat active-run.path)")
[[ "$run" == "$root/deepinfer-pr285/single-run."* ]]
cmp -- "$reference/fixed-answer-262144.json" "$run/fixed-answer-262144.json"
cmp -- native-w8-prefill.sha256 "$run/native-w8-prefill.sha256"
cmp -- "$reference/prefill-vote-runtime.json" "$run/prefill-vote-runtime.json"
python3 -B - "$run/engine.log" <<'PY'
import re
import sys
ranks = set()
with open(sys.argv[1]) as logs:
    for record in logs:
        row = re.search(r"Native W8A8 Prefill active rank=(\d+) rows=(\d+) capacity=(\d+) dispatch_rows=(\d+)", record)
        if row:
            rank, rows, capacity, dispatch_rows = map(int, row.groups())
            if rows > 2054 or capacity != 2080 or dispatch_rows != 1056:
                raise ValueError("Unexpected model Prefill padding")
            ranks.add(rank)
if ranks != set(range(16)):
    raise ValueError("The native adapter was not observed on every production rank")
PY
python3 -B "$audit" "$run" --engine deepinfer --profiles 262144 \
    --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" >native-cold256-sqlite.json.next
mv -f -- native-cold256-sqlite.json.next native-cold256-sqlite.json
printf 'native-adapter-cold256-qualified\n' >trial.phase
