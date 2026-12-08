#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -- "$1")
root=$(realpath -- "$2")
preceding=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
legacy=$(realpath -- "$6")
auditor=$(realpath -- "$7")
receipt_tools=$(realpath -- "$8")
cd -- "$job"
exec {guard}>probe.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >probe.exit.next
    mv -f -- probe.exit.next probe.exit
}
trap finish EXIT
trap 'exit 143' TERM

parent="$root/pr3011-cold-tier.706PO3"
original="$root/run-pr3011-colocated-dp-dspark-706PO3.sh"
reference=$(realpath -- "$(cat "$parent/run.path")")
[[ "$reference" == "$root"/xllm-a3-pr3011-run.* ]]
printf '%s\n' \
    "0f140eff0467b974b28016548340a4cddbebbe395096947ec077ab629569bc1f  $original" \
    "563945261bb7d7a6e62527382149caa389da88ab32406a0e50b5cada1a9596fd  $parent/xllm" \
    "992bb01436183d1e270654ad6449c62cd730261139ddea09d9a926cf68f799f8  $parent/deepseek_v41.py" \
    "abaac5f8c9e505b0f59917802455e488f53ac76c07485a223ef5445984bbbd2f  $parent/deepseek_v41_engram.py" \
    "c7b5b0a0561928e780ca7fb38bd6d1962583046f7e7a8326bc05740b494a413e  $parent/run_xllm_aisbench.py" \
    "f673e8ee49e887d4d4c188fbeff25b21df17ab085b10e84703ca71fd9a43bf08  $parent/runtime_table/prefill_swa.py" \
    "f8d9e5b811c91ceaab8cea37e01f9656b5f967b2a2dd7cde995a691e1bc52f10  $parent/runtime_table/private_swa.py" \
    "fbb0900bad582a7ba0a6c8fec018aeea6b2d6c6c4f699294026979c2375b477b  $parent/triton-seed/seed-manifest.json" \
    "d1c1d8f9eff38501fcd457e7ae9009f0b6bceee7b713e573db86b875f02893b5  $reference/aisbench/formal_131072_validated.json" \
    "d9eb2e37478133ce966136330ff3d2c2a639a4bc5c150de23e15eb321a0e52d0  $reference/fixed-answer-131072.json" \
    "23c79190831a563a270e0373a245d9114e9b2885caf32771d8c3de707179f64d  $auditor" |
    tee accepted-setup.sha256 | sha256sum --check --strict
sha256sum --check --strict upload.sha256
(cd -- "$root" && sha256sum --check --strict --quiet workload.sha256)
(cd -- "$model" && sha256sum --check --strict --quiet "$root/model-controls.sha256")

stage=$(mktemp -d "$root/pr3011-cold-tier.XXXXXX")
printf '%s\n' "$stage" >probe-stage.path
printf 'Diagnostic route observation. Exclude from performance scoring.\n' >measurement-scope.txt
cp --reflink=auto --preserve=mode -- "$parent/xllm" "$stage/"
cp -a -- "$parent/runtime_table" "$parent/run_xllm_aisbench.py" "$stage/"
package="$root/reference-images/xllm-a3-pr3011/package/xllm/python/model_executor"
python3 -B prepare_xllm_decode_route_probe.py "$package/executor.py" "$package/runners/decode_acl_graph.py" \
    "$stage/route-probe" >probe-overlay.json
(
    cd -- "$stage"
    printf '%s\n' \
        '3de23473e3f7680d838df5e6be2af8f51ce0f40634ffb66cea94c9623f54cf70  route-probe/executor.py' \
        '79b06f3fd4487cdb83e364e21894b5eb68fd5c87b18b01b2f98b1c5c62324a53  route-probe/decode_acl_graph.py' |
        sha256sum --check --strict
)
runner="$root/run-pr3011-cold128-route-probe-${stage##*.}.sh"
python3 -B - "$original" "$runner" <<'PY'
from pathlib import Path
import sys

original, output = map(Path, sys.argv[1:])
source = original.read_text()
marker = "python_overlays=()\n"
assert source.count(marker) == 1
mount = '''python_overlays+=(
  -e XLLM_TASK18_DECODE_ROUTE_PROBE=1
  -v "$pr3011_run_stage/route-probe/executor.py:$package/xllm/python/model_executor/executor.py:ro"
  -v "$pr3011_run_stage/route-probe/decode_acl_graph.py:$package/xllm/python/model_executor/runners/decode_acl_graph.py:ro"
)
'''
with output.open("x") as stream:
    stream.write(source.replace(marker, marker + mount))
PY
bash -n "$runner"
sha256sum "$runner" >probe-launcher.sha256

printf 'waiting-for-deepinfer-cold32-terminal\n' >probe.phase
pid=$(cat "$preceding/pacing.pid")
deadline=$((SECONDS + 18000))
until [[ -s "$preceding/pacing.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/pacing.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
status=$(cat "$preceding/pacing.exit")
if [[ "$status" != 0 ]]; then
    [[ "$status" == 1 && $(cat "$preceding/pacing.phase") == starting-cold32-prefill12288-any4 ]] || exit 77
    preceding_run=$(realpath -- "$(cat "$preceding/arm/active-run.path")")
    [[ -z $(docker ps -aq --filter "name=task18-deepinfer285-${preceding_run##*.}") ]] || exit 77
    grep -qF 'Phases with compilation excluded from steady-state scoring' "$preceding/candidate.log" || exit 77
    python3 -B - "$preceding_run/aisbench" <<'PY' >predecessor-handoff.json
from hashlib import sha256
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
receipts = {}
for label, count in (("warmup", 16), ("formal", 32)):
    raw = (directory / f"{label}_32768_validated.json").read_bytes()
    item = json.loads(raw)
    request = item["request"]
    assert (request["input_tokens"], request["successful"], request["output_tokens"]) == (32768, count, 1024)
    assert request["exact_actual_inputs_match_shared_dataset"]
    assert item["timing"]["SQLite_contained_by_CLI_wall"]
    receipts[label] = {"sha256": sha256(raw).hexdigest(), "steady": item["steady_activity_passed"]}
assert not all(row["steady"] for row in receipts.values())
raw = (directory / "ownership.jsonl").read_bytes()
samples = [json.loads(line) for line in raw.splitlines()]
assert samples and all((row["task_pids"], row["foreign_processes"]) == (16, 0) for row in samples)
print(json.dumps({"reason": "completed benchmark excluded for compile activity",
                  "receipts": receipts, "ownership_sha256": sha256(raw).hexdigest()}, indent=2))
PY
fi

export XLLM_RUNTIME_PROFILE=pr3011 TASK18_LEGACY_NPU_LOCK_DIR="$legacy"
export TASK18_XLLM_DEVICE_WAIT_SECONDS=2700 TASK18_XLLM_PR3011_RUN_STAGE="$stage"
export TASK18_XLLM_PR3011_ENGRAM_GATE_OVERLAY="$parent/deepseek_v41_engram.py"
export TASK18_XLLM_PR3011_MEGA_MOE_OVERLAY="$parent/deepseek_v41.py"
export TASK18_XLLM_PR3011_TRITON_SEED="$parent" TASK18_XLLM_PR3011_KV_HEADROOM=1
printf 'running-cold128-route-diagnostic\n' >probe.phase
bash "$runner" "$model" "$pool" "$root/log/cold32-benchmark.lock" 131072 >benchmark.log 2>&1
run=$(realpath -- "$(cat "$stage/run.path")")
[[ "$run" == "$root"/xllm-a3-pr3011-run.* ]]
printf '%s\n' "$run" >run.path
python3 -B "$auditor" "$run" --engine xllm --profiles 131072 \
    --receipt-tools "$receipt_tools" --reference-tools "$root/aisbench-tools" >diagnostic-sqlite.json
python3 -B audit_xllm_decode_route_probe.py "$run" diagnostic-sqlite.json >decode-routes.json
printf 'cold128-route-diagnostic-audited\n' >probe.phase
