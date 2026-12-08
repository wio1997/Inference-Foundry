#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
xllm_pair=$(realpath -- "$2")
any2=$(realpath -- "$3")
shift 3
cd -- "$stage"
exec {guard}>dependency.lock
flock -n "$guard"

finish() {
    local rc=$?
    printf '%s\n' "$rc" >pacing.exit.next
    mv -f -- pacing.exit.next pacing.exit
}
trap finish EXIT
trap 'exit 143' TERM

[[ $(cat "$any2/pacing.exit") == 0 ]]
printf '%s\n' \
    "b1ab7fab8c82eb181925608e94cdd1e0cb3ef3fa3083d5dd1075adca3fb27e84  $any2/candidate-native-cold64.json" \
    "834e386899cfa77cfbc54c0175281c09adea577b66f89677972e60f0d92e0e08  $any2/packed-source.sha256" |
    sha256sum --check --strict --quiet
(cd -- "$any2" && sha256sum --check --strict --quiet pacing-inputs.sha256)

mkdir -- arm
while read -r _ rel; do
    if [[ "$rel" == arm/* && "$rel" != arm/run_yoco140_alltoall_any2.sh ]]; then
        cp -p -- "$any2/$rel" "$rel"
    fi
done <"$any2/pacing-inputs.sha256"
cp -a --reflink=auto -- "$any2/arm/packed-source" arm/
(cd -- arm/packed-source && sha256sum --check --strict --quiet "$any2/packed-source.sha256")
cp -p -- "$any2/audit_native_four_tier_receipts.py" .

python3 -B - "$any2" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

previous = Path(sys.argv[1])
old_launcher = "arm/run_yoco140_alltoall_any2.sh"
new_launcher = "arm/run_yoco140_alltoall_any4.sh"
controller = "run_deepinfer_any2_after_main_replays.sh"
old = (previous / old_launcher).read_bytes()
setting = b"export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=2"
assert old.count(setting) == 1
Path(new_launcher).write_bytes(old.replace(setting, setting[:-1] + b"4"))
script = (previous / controller).read_bytes()
assert script.count(b"run_yoco140_alltoall_any2.sh") == 1
Path(controller).write_bytes(script.replace(b"run_yoco140_alltoall_any2.sh", b"run_yoco140_alltoall_any4.sh")
                            .replace(b"starting-native-cold64-any2", b"starting-native-cold64-any4"))
with Path("pacing-inputs.sha256").open("x") as manifest:
    for line in (previous / "pacing-inputs.sha256").read_text().splitlines():
        checksum, filename = line.split(maxsplit=1)
        if filename == old_launcher:
            filename = new_launcher
            checksum = sha256(Path(filename).read_bytes()).hexdigest()
        elif filename == controller:
            checksum = sha256(Path(filename).read_bytes()).hexdigest()
        manifest.write(f"{checksum}  {filename}\n")
PY
bash -n arm/run_yoco140_alltoall_any4.sh
bash -n run_deepinfer_any2_after_main_replays.sh
sha256sum --check --strict --quiet pacing-inputs.sha256

printf 'waiting-for-current-xllm-cold32-pair\n' >pacing.phase
pid=$(cat "$xllm_pair/pair.pid")
deadline=$((SECONDS + 46800))
until [[ -s "$xllm_pair/pair.exit" ]]; do
    kill -0 "$pid" 2>/dev/null || [[ -s "$xllm_pair/pair.exit" ]] || exit 76
    ((SECONDS < deadline)) || exit 75
    sleep 30
done
[[ $(cat "$xllm_pair/pair.exit") == 0 ]]
exec bash run_deepinfer_any2_after_main_replays.sh "$stage" "$@"
