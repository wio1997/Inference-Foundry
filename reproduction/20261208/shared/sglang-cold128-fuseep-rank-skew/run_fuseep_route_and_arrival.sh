#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e "$1")
capture=$2
incumbent=$(realpath -e "$3")
pool=$(realpath -e "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -e "$5")
prebuilt=("${@:6}")
cd "$job"
exec {guard}>run.lock
flock -n "$guard"
[[ ! -e run.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >run.exit.next
    mv -- run.exit.next run.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict --quiet SHA256SUMS

if [[ "$capture" == "-" ]]; then
    (( ${#prebuilt[@]} > 0 ))
else
    capture=$(realpath -e "$capture")
    printf 'waiting-for-cold128-observer\n' >run.phase
    pid=$(cat "$capture/run.pid")
    deadline=$((SECONDS + 5400))
    until [[ -s "$capture/run.exit" ]]; do
        ps -p "$pid" -o args= | grep -Fq "$capture/" || [[ -s "$capture/run.exit" ]] || exit 76
        (( SECONDS < deadline )) || exit 75
        sleep 20
    done
    [[ $(cat "$capture/run.exit") == 0 ]]
    sha256sum --check --strict --quiet "$capture/rank-receipts.sha256"
    source_stage=$(realpath -e -- "$(cat "$capture/candidate.path")")
    source_data="$source_stage/runtime/fuseep-rank-skew"
fi
if (( ${#prebuilt[@]} == 0 )); then
    python3 -B summarize_cold128_fuseep_rank_skew.py "$source_data" >cold128-rank-skew.json
    python3 -B - "$source_data" <<'PY'
import json
import sys
from pathlib import Path
from rebuild_fuseep_route_fixture import fixture

source = Path(sys.argv[1])
summary = json.loads(Path("cold128-rank-skew.json").read_bytes())
eligible = [case for case in summary["samples"] if min(case["local_rows"]) > 0]
for name, select in (("small", lambda x: max(x["local_rows"]) <= 32),
                     ("large", lambda x: max(x["local_rows"]) == 2048)):
    cases = [case for case in eligible if select(case) and sum(case["active_rows"]) > 0]
    if cases:
        chosen = max(cases, key=lambda case: case["max_rank_stream_ms"])
        path = Path(f"{name}-fixture.json")
        path.write_text(json.dumps(fixture(source, chosen["ordinal"], chosen["layer"]), indent=2) + "\n")
PY
    shopt -s nullglob
    fixtures=(*-fixture.json)
else
    for file in "${prebuilt[@]}"; do
        [[ "$file" =~ ^[a-zA-Z0-9_-]+-fixture\.json$ && -f "$file" ]]
    done
    fixtures=("${prebuilt[@]}")
fi
(( ${#fixtures[@]} > 0 ))
printf '%s\n' "${fixtures[@]}" >selected-fixtures.txt
sha256sum -- "${fixtures[@]}" >fixtures.sha256

provider=/ref/continuation_G58_provider_isolation_20261115/provider4/custom_transformer
binding=/ref/continuation_G57_binding_isolation_20261115/build/sglang_dsv41_fused_hidden.so
printf '%s  %s\n' \
    5e7735b6b84626596a5eb7ac6e4b2a028fa227ee8f267f435ca6cd5f4928fbea "$incumbent/${provider#/ref/}/op_api/lib/libcust_opapi.so" \
    c770f93b60054c0f10313f158a51f4e807c84a8ad39f78cbbfb9e16fa029db18 "$incumbent/${binding#/ref/}" \
    | sha256sum --check --strict --quiet

source ./acquire_910c_node.sh
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$job/npu-before.txt" 900
[[ -z $(ss -Hl 'sport = :29597') ]]
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
for input in "${fixtures[@]}"; do
    tag=${input%-fixture.json}
    output="$job/results/$tag"
    mkdir -p "$output/ascend"
    name="task18-fuseep-route-and-arrival-$tag-${job##*.}"
    printf '%s\n' "$name" >"$tag.container"
    printf 'running-%s-route-and-arrival\n' "$tag" >run.phase
    status=0
    timeout --kill-after=30 600 docker run --rm --runtime ascend --network host --name "$name" \
        --cpus=24 --memory=64g --ulimit core=0:0 --label task=TASK-18 --label "task18.run=$name" \
        -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -e TORCH_EXTENSIONS_DIR=/output/torch-extensions \
        -e HCCL_OP_EXPANSION_MODE=AIV -e HCCL_BUFFSIZE=1024 -e HCCL_IF_BASE_PORT=62004 \
        -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=90 -e ASCEND_PROCESS_LOG_PATH=/output/ascend \
        -e "ASCEND_CUSTOM_OPP_PATH=$provider" \
        -v "$incumbent:/ref:ro" -v "$job:/probe:ro" -v "$output:/output" --entrypoint python3 "$image" \
        -B /probe/clone3_compat_exec.py python3 -Bu /probe/run_compact_probe_ranks.py \
        /probe/probe_fuseep_route_and_arrival.py "/probe/$input" "$binding" "$provider/op_api/lib/libcust_opapi.so" /output \
        >"$job/$tag.log" 2>&1 || status=$?
    if [[ $(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null || true) == true ]]; then
        docker wait "$name" >"$job/$tag.container.wait" || true
    fi
    (( status == 0 )) || exit "$status"
    [[ $(find "$output" -maxdepth 1 -name 'rank-??.json' -type f | wc -l) == 16 ]]
done
printf 'fuseep-route-arrival-fixture-complete\n' >run.phase
