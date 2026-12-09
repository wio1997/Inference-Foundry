#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(realpath -e -- "$1")
base=$(realpath -e -- "$2")
ref64=$(realpath -e -- "$3")
ref256=$(realpath -e -- "$4")
preceding=$(realpath -e -- "$5")
ep16=$(realpath -e -- "$6")
pool=$(realpath -e -- "$7")
legacy=$(realpath -e -- "$8")
mode=${9:-run}
[[ "$mode" == run || "$mode" == prepare ]]
cd -- "$job"
exec {guard}>queue.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >"$mode.exit.next"
    mv -f -- "$mode.exit.next" "$mode.exit"
}
trap finish EXIT
trap 'exit 143' TERM
[[ $(cat "$ep16/queue.exit") == 0 && $(cat "$base/formal.exit") == 0 ]]
sha256sum --check --quiet --strict upload.sha256
printf '%s\n' \
    "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247  $base/payload.tar.gz" \
    "dd3f4cbaf0ca5403640cb9badeb6ca5ddc1fd9e8e2b4ce174b7101e3e0733c92  $base/run_sglang_a3_tail_formal.sh" \
    "31943836107de94e76b160f86ced89f3e0745abcbec5ecacbc81d5d51411a8c1  $base/independent-sqlite.R5CPCz/export_sglang_receipt.py" |
    sha256sum --check --strict
(cd -- "$ep16" && sha256sum --check --strict --quiet fixture.sha256)
model=$(realpath -e -- "$(cat "$base/model.path")")
(cd -- "$model" && sha256sum --check --quiet --strict "$base/peer-support/model-controls.sha256")

if [[ -s prepare.exit ]]; then
    [[ $(cat prepare.exit) == 0 ]]
else
    printf 'staging-owner-count-long-tiers\n' >queue.phase
    for profile in 65536 131072 262144; do
        case "$profile" in
            65536) reference="$ref64";;
            131072) reference="$base";;
            262144) reference="$ref256";;
        esac
        candidate=$(mktemp -d "$job/candidate-$profile.XXXXXX")
        printf '%s\n' "$candidate" >"candidate-$profile.path"
        tar --no-same-owner --touch -xzf "$base/payload.tar.gz" -C "$candidate"
        (cd -- "$candidate" && sha256sum --check --quiet --strict transfer-files.sha256)
        cp -p -- "$base/run_sglang_a3_tail_formal.sh" "$candidate/"
        cp -a -- "$base/peer-support" "$base/smoke-reference" "$candidate/"
        printf '%s\n' "$model" >"$candidate/model.path"
        python3 -B clone_selected_fusion_launch.py "$reference" "$candidate" "profile-$profile.json" \
            >"rebased-$profile-launch.json"
        mkdir -- "$candidate/owner-count-overlay"
        if [[ "$profile" == 65536 ]]; then
            wrapper=$(python3 -B - "$candidate/launch.sh" <<'PY'
from pathlib import Path
import shlex
import sys

args = shlex.split(Path(sys.argv[1]).read_text())
print(next(x.split(":", 1)[0] for x in args if x.endswith("/npu/moe/fuseep_dsv41.py:ro")))
PY
)
            python3 -B prepare_selected_fuseep_owner_count.py "$wrapper" \
                "$candidate/owner-count-overlay/fuseep_dsv41.py" >"owner-$profile-render.json"
        else
            cp -p -- "$ep16/fuseep_dsv41.py" "$candidate/owner-count-overlay/"
        fi
        cp -p -- "$ep16/fuseep_owner_counts.py" "$candidate/owner-count-overlay/"
        python3 -B bind_selected_owner_count.py "$candidate" "$profile" >"candidate-$profile-launch.json"
        (
            cd -- "$candidate"
            python3 -B - <<'PY'
import hashlib
import json
from pathlib import Path

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

review = Path("launch-review.json")
r = json.loads(review.read_text())
r["formal_launch_sha256"] = digest("launch.sh")
review.write_text(json.dumps(r, indent=2) + "\n")
manifest = Path("inputs.sha256")
lines = []
for line in manifest.read_text().splitlines():
    old, name = line.split(maxsplit=1)
    if name in {"launch.sh", "launch-review.json"}:
        old = digest(name)
    lines.append(f"{old}  {name}")
for name in ("owner-count-overlay/fuseep_dsv41.py", "owner-count-overlay/fuseep_owner_counts.py"):
    lines.append(f"{digest(name)}  {name}")
manifest.write_text("\n".join(lines) + "\n")
PY
            sha256sum --check --quiet --strict inputs.sha256
            bash -n launch.sh
            python3 -B runtime/run_benchmark.py --engine sglang --runtime-root "$candidate/runtime" \
                --model-path "$model" --profiles "$profile" >aisbench-short-command-plan.json
            sha256sum launch.sh >prepared-launch.sha256
        )
    done
fi
if [[ "$mode" == prepare ]]; then
    printf 'selected-owner-count-long-tiers-prepared\n' >queue.phase
    exit 0
fi

printf 'waiting-for-deepinfer-cold32-slot-vote-terminal\n' >queue.phase
pid=$(cat "$preceding/pair.pid")
deadline=$((SECONDS + 21600))
until [[ -s "$preceding/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$preceding/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$preceding/pair.exit") == 0 ]] || exit 77

for profile in 65536 131072 262144; do
    case "$profile" in
        65536) reference="$ref64";;
        131072) reference="$base";;
        262144) reference="$ref256";;
    esac
    candidate=$(realpath -e -- "$(cat "candidate-$profile.path")")
    [[ "$candidate" == "$job/candidate-$profile."* && ! -e "$candidate/formal.exit" ]]
    (cd -- "$candidate" && sha256sum --check --quiet --strict prepared-launch.sha256)
    printf 'running-primary-owner-counts-%s\n' "$profile" >queue.phase
    bash "$candidate/run_sglang_a3_tail_formal.sh" "$candidate" "$candidate/smoke-reference" "$pool" "$legacy" \
        "$candidate/peer-support/recipe" "" "$profile" >"formal-$profile.log" 2>&1
    [[ $(cat "$candidate/formal.exit") == 0 ]]
    cmp -- "$reference/fixed-answer-$profile.json" "$candidate/fixed-answer-$profile.json"
    report=$(find "$candidate/runtime/results/sglang" -type f -name accepted_phases.json -printf '%h\n' -quit)
    python3 -B "$base/independent-sqlite.R5CPCz/export_sglang_receipt.py" "$report" \
        --reference-tools "$candidate/runtime" --profiles "$profile" >"primary-owner-count-$profile-sqlite.json"
done
printf 'selected-owner-count-long-tiers-complete\n' >queue.phase
