#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
source_runtime=$(realpath -- "$2")
receipt=$(realpath -- "$3")
pool=$(realpath -- "$4")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "$8")
benchmark_lock=$(realpath -- "$5")
numeric=$(realpath -- "$6")
prior=$(realpath -- "$7")
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$root"
[[ "$stage" == "$root/log/sglang-prefill-delay-allocator."* ]]
[[ "$source_runtime" == "$root/sglang-fusion-inputs/two-donor-runtime."* ]]
[[ "$prior" == "$root/log/deepinfer-prefill-online-head32."*"/probe.exit" ]]
[[ -f "$benchmark_lock" && -d "$pool" && -d "$TASK18_LEGACY_NPU_LOCK_DIR" ]]
(cd "$stage" && sha256sum --check --quiet SHA256SUMS)
exec {queue_fd}>"$root/log/sglang-prefill-delay-allocator.lock"
flock -n "$queue_fd"

finish() {
    status=$?
    printf '%s\n' "$status" >"$stage/run.exit.next"
    mv -f -- "$stage/run.exit.next" "$stage/run.exit"
}
trap finish EXIT
trap 'exit 143' TERM

deadline=$((SECONDS + 43200))
until [[ -s "$prior" ]]; do
    ((SECONDS < deadline)) || exit 75
    sleep 45
done

source "$root/acquire_910c_node.sh"
runtime=
while ((SECONDS < deadline)); do
    if timeout --kill-after=3 15 npu-smi info >"$stage/npu.txt.next" 2>/dev/null; then
        mv -f -- "$stage/npu.txt.next" "$stage/npu.txt"
        if task18_910c_node_idle "$stage/npu.txt" "${TASK18_MAX_IDLE_HBM_MIB:-16384}"; then
            if [[ -z "$runtime" ]]; then
                runtime=$(ionice -c 3 nice -n 15 python3 - "$source_runtime" "$receipt" "$root/sglang-fusion-inputs" "$stage/candidate.py" <<'PY'
from pathlib import Path
import json
import sys

from stage_sglang_two_donor_runtime import checksum, copy_verified, restage_fusion

source, receipt, parent, patch = map(Path, sys.argv[1:])
target = restage_fusion(source, receipt, parent)
overlay = target / "fixed-allocator.py"
expected = "4cb7ad2141edf27ffc39282efa7b62f09bc85c6ccda5b8cd21807c953db62142"
copy_verified(patch, overlay, expected)
dest = "/usr/local/python3.12.15/lib/python3.12/site-packages/sgl_kernel_npu/mem_cache/allocator.py"
argv_file = target / "fusion-launch-argv.json"
argv = json.loads(argv_file.read_text())
assert not any(dest in value for value in argv)
assert argv[:2] == ["docker", "run"]
before = checksum(argv_file)
index = argv.index("--entrypoint")
argv[index:index] = ["-v", f"{overlay}:{dest}:ro"]
argv_file.write_text(json.dumps(argv, indent=2) + "\n")
(target / "allocator-overlay.json").write_text(json.dumps({
    "source_launch_sha256": before,
    "patched_launch_sha256": checksum(argv_file),
    "candidate_sha256": expected,
    "allocator_path": dest,
}, indent=2) + "\n")
print(target)
PY
)
                printf '%s\n' "$runtime" >"$stage/runtime.path"
            fi
            status=0
            TASK18_SGLANG_DONOR_ABLATION=prefill-delay TASK18_SGLANG_DEVICE_WAIT_SECONDS=90 \
              timeout --kill-after=45 12300 bash "$root/run_sglang_two_donor_smoke.sh" \
                "$runtime" "$pool" "$benchmark_lock" "$numeric" || status=$?
            [[ "$status" == 73 && ! -e "$runtime/baseline/sglang/server.log" ]] || exit "$status"
        fi
    fi
    sleep 45
done
exit 75
