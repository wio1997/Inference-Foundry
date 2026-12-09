#!/usr/bin/env bash
set -euo pipefail
umask 077

pair=$(realpath -e -- "$1")
reference=$(realpath -e -- "$2")
image_receipt=$(realpath -e -- "$3")
pool=$(realpath -e -- "$4")
legacy=$(realpath -e -- "$5")
geometry=$(realpath -e -- "$6")
kernel=$(realpath -e -- "$7")
routed_smoke=$(realpath -e -- "$8")
shared_smoke=$(realpath -e -- "$9")
profile=${10}
case "$profile" in 32768|65536|131072|262144) ;; *) exit 64 ;; esac
cd "$pair"
exec {guard}>pair.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM
sha256sum --check --strict upload.sha256

sinkhorn=$(realpath -e -- "${11:?Expected the CANN 9.3 Prefill Sinkhorn probe}")
printf 'waiting-for-cann93-prefill-sinkhorn-probe\n' >pair.phase
pid=$(cat "$sinkhorn/probe.pid")
deadline=$((SECONDS + 1200))
until [[ -s "$sinkhorn/probe.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$sinkhorn/probe.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 10
done
[[ $(cat "$sinkhorn/probe.exit") == 0 ]]
cmp -- "$sinkhorn/sglang_cann93_prefill_sinkhorn.py" sglang_cann93_prefill_sinkhorn.py
if [[ -n "${13:-}" ]]; then
    predecessor=$(realpath -e -- "${13}")
    printf 'waiting-for-deepinfer-cold32-compact-mc2\n' >pair.phase
    if [[ ! -s "$predecessor/candidate.exit" ]]; then
        pid=$(cat "$predecessor/candidate.pid")
        deadline=$((SECONDS + 21600))
        until [[ -s "$predecessor/candidate.exit" ]]; do
            kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/candidate.exit" ]] || exit 76
            ((SECONDS < deadline)) || exit 75
            sleep 30
        done
    fi
    [[ $(cat "$predecessor/candidate.exit") == 0 ]]
fi

for predecessor in "$routed_smoke" "$shared_smoke"; do
    printf 'waiting-for-%s\n' "${predecessor##*/}" >pair.phase
    pid=$(cat "$predecessor/smoke.pid")
    deadline=$((SECONDS + 5400))
    until [[ -s "$predecessor/smoke.exit" ]]; do
        kill -0 "$pid" 2>/dev/null || [[ -s "$predecessor/smoke.exit" ]] || exit 76
        ((SECONDS < deadline)) || exit 75
        sleep 30
    done
    [[ $(cat "$predecessor/smoke.exit") == 0 ]]
done

modes=(native-routed native-shared)
if [[ -n "${12:-}" ]]; then
    routed=$(realpath -e -- "${12}")
    [[ $(cat "$routed/smoke.exit") == 0 && -s "$routed/formal-independent.json" && -s "$routed/fixed-answer-$profile.json" ]]
    read -r image _ <"$image_receipt/candidate-image.txt"
    python3 -B - "$routed/launch-review.json" "$profile" "$image" <<'PY'
import json
import os
from pathlib import Path
import sys

path, profile, image = sys.argv[1:]
launch = json.loads(Path(path).read_bytes())
assert launch["mode"] == "native-routed" and launch["formal_profile"] == int(profile) and launch["image"] == image
capacity = os.environ.get("TASK18_CANN93_MAX_TOTAL_TOKENS")
assert launch.get("token_capacity_override") == (int(capacity) if capacity is not None else None)
PY
    for file in sglang_full_native_mega_moe.py sglang_cann93_prefill_sinkhorn.py sglang_cann93_partial_rotary.py \
        prepare_cann93_formal_stage.py prepare_cann93_model_kernel_dispatch.py; do
        cmp -- "$routed/$file" "$file"
    done
    printf '%s\n' "$routed" >native-routed.path
    modes=(native-shared)
fi

for mode in "${modes[@]}"; do
    arm=$(mktemp -d "$pair/$mode.XXXXXX")
    printf '%s\n' "$arm" >"$mode.path"
    while read -r _ file; do
        cp -p -- "$file" "$arm/$file"
    done <upload.sha256
    cp -p upload.sha256 "$arm/"
    prior=-
    if [[ "$mode" == native-shared ]]; then
        prior=$(cat native-routed.path)
    fi
    printf 'running-%s-cold%s\n' "$mode" "$((profile / 1024))" >pair.phase
    bash "$arm/run_sglang_cann93_model_smoke.sh" "$arm" "$reference" "$image_receipt" "$pool" \
        "$legacy" "$mode" "$geometry" "$prior" "$kernel" "$profile" >"$arm/controller.log" 2>&1
    [[ $(cat "$arm/smoke.exit") == 0 && -s "$arm/formal-independent.json" ]]
done

routed=$(cat native-routed.path)
shared=$(cat native-shared.path)
cmp -- "$routed/fixed-answer-$profile.json" "$shared/fixed-answer-$profile.json"
python3 -B - "$routed" "$shared" "$profile" <<'PY' >qualified-pair.json
from hashlib import sha256
import json
from pathlib import Path
import sys

control, candidate = map(Path, sys.argv[1:3])
profile = int(sys.argv[3])
arms = {}
for arm in (control, candidate):
    raw = (arm / "formal-independent.json").read_bytes()
    report = json.loads(raw)
    assert report["engine"] == "sglang"
    warmup, formal = report["phases"]
    for n, phase in ((16, warmup), (32, formal)):
        assert (phase["input_tokens"], phase["valid_requests"], phase["peak_client_concurrency"],
                phase["output_tokens_per_request"]) == (profile, n, 16, 1024)
        assert not phase["steady_activity"]["observed_activity"]
    names = ("ttft_mean_ms", "ttft_p99_ms", "tpot_mean_ms", "tpot_p99_ms")
    metric, = report["formal_metrics"]
    tag = "routed" if arm == control else "shared"
    arms[tag] = {
        "output_tps": formal["output_tokens_per_s"],
        "client_duration_s": formal["client_duration_s"],
        "latency_ms": {name: metric[name] for name in names},
        "receipt_sha256": sha256(raw).hexdigest(),
    }
quality = (control / f"fixed-answer-{profile}.json").read_bytes()
print(json.dumps({
    "scope": "Same-host 1017 W8A8 native routed versus native shared Verify under CANN 9.3.",
    "input_tokens": profile,
    "fixed_answer_sha256": sha256(quality).hexdigest(),
    "arms": arms,
    "shared_tps_change_pct": 100 * (arms["shared"]["output_tps"] / arms["routed"]["output_tps"] - 1),
}, indent=2))
PY
printf 'native-routed-and-shared-formal-verified\n' >pair.phase
