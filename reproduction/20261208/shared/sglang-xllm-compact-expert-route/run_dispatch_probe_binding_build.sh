#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$(realpath -e "$1")
cd "$work"
exec {guard}>build.lock
flock -n "$guard"
[[ ! -e build.exit ]]
finish() {
    local status=$?
    printf '%s\n' "$status" >build.exit.next
    mv -f -- build.exit.next build.exit
}
trap finish EXIT
trap 'exit 143' TERM

sha256sum --check --strict --quiet SHA256SUMS
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
name="task18-xllm-compact-bridge-${work##*.}"
timeout --kill-after=30 900 docker run --rm --runtime runc --network none --name "$name" \
    --label task=TASK-18 --label "task18.run=$name" --cpus=1 --memory=8g \
    -e ASCEND_VISIBLE_DEVICES=void -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v "$work:/work" -w /work --entrypoint python3 "$image" \
    -B /work/clone3_compat_exec.py python3 -B /work/build_dispatch_probe_binding.py /work >binding-build.json.next
mv -f -- binding-build.json.next binding-build.json
