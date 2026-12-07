#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
packed=$(realpath -- "$2")
candidate=$(realpath -- "$3")
model=$(realpath -- "$4")
pool=$(realpath -- "$5")
launcher=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ "$packed" == "$root"/log/deepinfer-packed-service.long-remaining.* ]]
[[ "$candidate" == "$root"/log/deepinfer-prefill-coalescing-runtime.* ]]
[[ $(cat "$packed/remaining.exit") == 0 && $(cat "$candidate/cpu-preflight.exit") == 0 ]]
(cd "$packed" && sha256sum --check --quiet SHA256SUMS packed-overlay.sha256)
(cd "$candidate" && sha256sum --check --quiet SHA256SUMS)

stage=$(mktemp -d "$root/log/deepinfer-packed-coalescing.XXXXXX")
cp -- "$launcher"/{compose_packed_coalescing_launcher.py,run_packed_coalescing_pair.sh} "$stage/"
cp -- "$packed"/{attention_backend.py,attention_prefill_packed.py,packed-overlay.sha256,packed-weight-load-chunked.patch} "$stage/"
cp -- "$packed"/{acquire_910c_node.sh,check_recent_ascend_containers.py,observe_deepinfer_startup.py,run_xllm_aisbench.py,probe_deepinfer_head32_quality.py} "$stage/"
ln -s "$packed/packed-source" "$stage/packed-source"
cd -- "$stage"
python3 -B compose_packed_coalescing_launcher.py "$packed/run_deepinfer_pr285_single.sh" \
    "$candidate/run_deepinfer_pr285_single.sh" run_deepinfer_pr285_single.sh
bash -n run_deepinfer_pr285_single.sh
bash -n run_packed_coalescing_pair.sh
sha256sum ./*.py ./*.sh ./*.patch packed-overlay.sha256 >SHA256SUMS
sha256sum --check --quiet SHA256SUMS packed-overlay.sha256

# Run the real setup checks, stopping before the launcher creates a work directory or requests devices.
sed '/^out=\$(mktemp -d /,$d' run_deepinfer_pr285_single.sh >pre-device-dry.sh
grep -q '^out=\$(mktemp -d ' run_deepinfer_pr285_single.sh
for polls in 0 4; do
    TASK18_DEEPINFER_TASK_ROOT="$root" TASK18_DEEPINFER_PREFILL_COALESCE_BUNDLE="$candidate" \
        TASK18_DEEPINFER_PREFILL_COALESCE_POLLS="$polls" TASK18_DEEPINFER_PACKED_PREFILL_DIR="$stage" \
        DEEPINFER_910C_CPU_WV_LAYOUT=1 DEEPINFER_910C_CPU_MOE_LAYOUT=1 TASK18_DEEPINFER_RETRY_PROFILES=65536 \
        TASK18_DEEPINFER_GPU_MEMORY_UTILIZATION=0.964 \
        bash pre-device-dry.sh "$model" "$pool" formal >"pre-device-dry-$polls.log" 2>&1
done
printf '0\n' >preflight.exit
printf '%s\n' "$stage"
