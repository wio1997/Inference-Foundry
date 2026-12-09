#!/usr/bin/env bash
set -euo pipefail
umask 077

out=$(realpath -e -- "$1")
job=$(realpath -e -- "$2")
diagnostic=$(realpath -e -- "$3")
recovery=$(realpath -e -- "$4")
control=$(realpath -e -- "$5")
vote_trial=$(realpath -e -- "$6")
model=$(realpath -e -- "$7")
pool=$(realpath -e -- "$8")
legacy=$(realpath -e -- "$9")
receipt_tools=$(realpath -e -- "${10}")
failed_resume=$(realpath -e -- "${11}")
profile_seed=$(realpath -e -- "${12}")
cd -- "$out"
exec {guard}>pair.lock
flock -n "$guard"
finish() {
    local code=$?
    printf '%s\n' "$code" >pair.exit.next
    mv -f -- pair.exit.next pair.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$job/pair.exit") == 77 && $(cat "$diagnostic/trace.exit") == 1 ]]
[[ $(cat "$failed_resume/pair.exit") == 1 ]]
grep -Fq '/aisbench/formal_131072_validated.json' "$failed_resume/arm-1.log"
grep -Fq 'The formal request trace does not contain exactly 32 valid completions' "$diagnostic/controller.log"
measured=$(realpath -e -- "$(cat "$diagnostic/run.path")")
printf '%s\n' \
    "3624106837d2630fcb3e0d1a6be7eadd49e82af9b343721f8636385c546f5525  $measured/fixed-answer-131072.json" \
    "8e8d743383483b06bb9506216af10151b418a6966c642b854f0d1926d6c055c6  $measured/aisbench/formal_131072_validated.json" |
    sha256sum --check --strict
if docker inspect "task18-deepinfer285-${measured##*.}" >/dev/null 2>&1; then
    exit 73
fi
python3 -B - "$recovery/cold128-tail-matched.json" "$measured/aisbench/ownership.jsonl" <<'PY'
from pathlib import Path
import json
import sys

trace, owners = map(Path, sys.argv[1:])
j = json.loads(trace.read_text())
if j["formal_validation_sha256"] != "8e8d743383483b06bb9506216af10151b418a6966c642b854f0d1926d6c055c6":
    raise ValueError("The recovered trace describes a different formal window")
samples = [json.loads(line) for line in owners.read_text().splitlines()]
if j["all_requests"]["requests"] != 32 or not samples or any(
    row["task_pids"] != 16 or row["foreign_processes"] for row in samples
):
    raise ValueError("Recovered request count or device ownership does not permit the handoff")
PY

(cd -- "$job" && sha256sum --check --quiet --strict upload.sha256)
for slot in 1 0; do
    arm="$job/arm-$slot"
    [[ ! -e "$arm/active-run.path" ]]
    printf '%s\n' \
        "e5753c1c69b6b6e2d0fe6fac3c5353a9262d0f1f03a7c3fb0b038e7fda320edb  $arm/launch.sh" \
        "66217b8af199ad81dafeab55fa3c3326f530853ede77f114189092a345c6a03f  $arm/seed_physical_ca.py" |
        sha256sum --check --strict
    cp -a --reflink=auto -- "$arm" "$out/arm-$slot"
    cp -- "$profile_seed" "$out/arm-$slot/seed_physical_ca.py"
done
bundle="$vote_trial/bundle"
(cd -- "$bundle" && sha256sum --check --quiet --strict SHA256SUMS)
previous=$(realpath -e -- "$(cat "$control/arm/active-run.path")")
root=${previous%/deepinfer-pr285/*}
[[ "$previous" == "$root/deepinfer-pr285/single-run."* ]]
printf '%s\n' \
    "642fc3c9fddc9da883a84eaa747707009101105736c13f033742d57b20a7b836  $previous/aisbench/formal_32768_validated.json" \
    "3ea9e948ee0ef2e9e90e20c3e7c17b93d4bf0e842922b7285b0e102d2a6b6087  $previous/fixed-answer-32768.json" |
    sha256sum --check --strict
(cd -- "$model" && sha256sum --check --quiet --strict "$root/model-controls.sha256")
engine_sha=c399830e166b837429d56d0f76cb6b4831bb8ec37205f0d19d8a98113e22b7b3
printf 'resuming-prepared-cold32-slot-vote-after-trace-audit\n' >pair.phase
sed -n '/^export TASK18_DEEPINFER_TASK_ROOT=/,$p' "$job/queue_primary_cold32_slot_vote.sh" >prepared-arms.sh
[[ $(grep -Fxc '    arm="$job/arm-$slot"' prepared-arms.sh) == 1 ]]
sed -i 's@^    arm="\$job/arm-\$slot"$@    arm="$out/arm-$slot"@' prepared-arms.sh
grep -Fxq '    arm="$out/arm-$slot"' prepared-arms.sh
bash -n prepared-arms.sh
source ./prepared-arms.sh
