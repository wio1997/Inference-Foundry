#!/usr/bin/env bash
set -euo pipefail
umask 077

pair=$(realpath -- "$1")
control=$(realpath -- "$2")
candidate=$(realpath -- "$3")
pool=$(realpath -- "$4")
legacy=$(realpath -- "$5")
profiles=("${@:6}")
if ((${#profiles[@]} == 0)); then
    profiles=(262144)
fi
for profile in "${profiles[@]}"; do
    [[ "$profile" =~ ^(32768|65536|131072|262144)$ ]] || exit 64
done
profile_label=selected-tiers
if ((${#profiles[@]} == 1)); then
    profile_label="cold$((profiles[0] / 1024))"
fi
clean_start=${TASK18_PAIR_CLEAN_START:-0}
[[ "$clean_start" == 0 || "$clean_start" == 1 ]]
[[ "$control" == "$pair/"* && "$candidate" == "$pair/"* && "$candidate" != "$control" ]]
cd -- "$pair"
exec {guard}>pair.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet pair-inputs.sha256
python3 -B - "$control" "$candidate" <<'PY'
import hashlib
import json
from pathlib import Path
import shlex
import sys

control, candidate = (Path(arg) for arg in sys.argv[1:])
record = json.loads((candidate / "interval-contrast.json").read_bytes())
assert (record["option"], record["control"], record["candidate"]) == ("--prefill-decode-interval", 1, 2)
for stage, key in ((control, "control_measured_launch_sha256"), (candidate, "candidate_launch_sha256")):
    assert hashlib.sha256((stage / "launch.sh").read_bytes()).hexdigest() == record[key]
    launch = shlex.split((stage / "launch.sh").read_text())
    model = Path((stage / "model.path").read_text().strip()).resolve(strict=True)
    asset_state = json.loads((stage / "runtime/assets-state.json").read_bytes())
    assert asset_state["phase"] == "assets_prepared" and Path(asset_state["model"]) == model
    model_mount, = (launch[i + 1] for i, flag in enumerate(launch[:-1])
                    if flag == "-v" and launch[i + 1].endswith(":/model:ro"))
    assert Path(model_mount.removesuffix(":/model:ro")).resolve(strict=True) == model
first, second = (shlex.split(shlex.split((stage / "launch.sh").read_text())[-1]) for stage in (control, candidate))
index = first.index(record["option"])
assert first[index + 1] == "1" and second[index + 1] == "2"
first[index + 1] = "2"
assert first == second
PY

run_arm() {
    local stage=$1 previous=$2
    bash "$stage/run_sglang_a3_tail_formal.sh" "$stage" "$stage/smoke-reference" "$pool" "$legacy" \
        "$stage/peer-support/recipe" "$previous" "${profiles[@]}" >"$stage/formal-controller.log" 2>&1 &
    local runner=$!
    printf '%s\n' "$runner" >"$stage/formal.pid"
    wait "$runner"
    [[ $(cat "$stage/formal.exit") == 0 ]]
    local profile
    for profile in "${profiles[@]}"; do
        [[ -s "$stage/fixed-answer-$profile.json" ]]
    done
    local report
    report=$(find "$stage/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
    python3 -B "$pair/export_sglang_receipt.py" "$report" --reference-tools "$stage/runtime" --profiles "${profiles[@]}" \
        >"$stage/independent-$profile_label.json.next"
    mv -f -- "$stage/independent-$profile_label.json.next" "$stage/independent-$profile_label.json"
}

printf 'running-%s-interval-1\n' "$profile_label" >pair.phase
run_arm "$control" ''
printf 'running-%s-interval-2\n' "$profile_label" >pair.phase
previous=$control
if [[ "$clean_start" == 1 ]]; then previous=; fi
run_arm "$candidate" "$previous"
printf 'both-%s-arms-independently-verified\n' "$profile_label" >pair.phase
