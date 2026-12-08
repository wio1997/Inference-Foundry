#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
base=$(realpath -- "$2")
pool=$(realpath -- "$3")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$4")
prior=$(realpath -- "$5")
cd "$stage"
exec {guard}>smoke.lock
flock -n "$guard"
image=sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517
name="task18-sglang-tail-${stage##*.}"
cleanup() {
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}} {{.Image}}' "$name" 2>/dev/null || true) == "$name $image" ]]; then
        docker stop --time 40 "$name" >/dev/null 2>&1 || true
        docker logs "$name" >docker.log 2>&1 || true
        docker rm "$name" >/dev/null 2>&1 || true
    fi
}
finish() {
    local status=$?
    cleanup
    printf '%s\n' "$status" >smoke.exit.next
    mv -- smoke.exit.next smoke.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet inputs.sha256
python3 -B prepare_a3_tail_smoke_launch.py "$base" "$stage" "$name" >launch-review.json
printf 'waiting-preceding-xllm\n' >smoke.phase
pid=$(cat "$prior/tier.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$prior/tier.exit" ]]; do
    kill -0 "$pid"
    ((SECONDS < deadline)) || exit 75
    sleep 20
done

printf 'acquiring-full-node\n' >smoke.phase
source ./acquire_910c_node.sh
TASK18_MAX_IDLE_HBM_MIB=16384 acquire_910c_node "$pool" "$stage/npu-before.txt" 7200
[[ -z $(ss -Hl 'sport = :18167') ]]
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
printf 'starting-sglang\n' >smoke.phase
bash launch.sh >server.log 2>&1 &
launcher=$!
deadline=$((SECONDS + 1800))
until curl --fail --silent --noproxy '*' --max-time 8 http://127.0.0.1:18167/health >health.txt; do
    kill -0 "$launcher" && ((SECONDS < deadline)) || exit 76
    sleep 15
done
curl --fail --silent --noproxy '*' --max-time 8 http://127.0.0.1:18167/v1/models >models.json
curl --fail --silent --noproxy '*' --max-time 8 http://127.0.0.1:18167/server_info >server-info.json
printf 'prefill-and-dspark-smoke\n' >smoke.phase
python3 -B probe_sglang_fusion_prefill.py models.json prefill-smoke.json
grep -m 1 'A3 bounded replay Prefill full_rows=' server.log >bounded-prefill.log
printf '32k-fixed-answer-check\n' >smoke.phase
timeout --kill-after=20 1200 docker exec -i -e no_proxy=127.0.0.1,localhost "$name" \
    python3 -B - a3-bounded-replay --input-tokens 32768 --url http://127.0.0.1:18167/v1/completions \
    <probe_deepinfer_head32_quality.py >fixed-answer-32768.json.next
mv -- fixed-answer-32768.json.next fixed-answer-32768.json
python3 -B - <<'PY'
import json
from pathlib import Path

receipt = json.loads(Path("fixed-answer-32768.json").read_bytes())
assert len(receipt["cases"]) == 16 and len(receipt["short_controls"]) == 2
assert all(row["exact_rendered_answer"] for group in ("cases", "short_controls") for row in receipt[group])
PY
