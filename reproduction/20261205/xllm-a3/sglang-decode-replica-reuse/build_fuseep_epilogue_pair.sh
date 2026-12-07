#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "$1")
cd -- "$stage"
sha256sum --check --quiet input.sha256
exec {guard}>build.lock
flock -n "$guard"
finish() {
    local status=$?
    printf '%s\n' "$status" >build.exit.next
    mv build.exit.next build.exit
}
trap finish EXIT
trap 'exit 143' TERM

image=sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c
[[ $(docker image inspect --format '{{.Id}} {{.Architecture}}' "$image") == "$image arm64" ]]
header=csrc/mc2/dispatch_ffn_combine/op_kernel/dispatch_ffn_combine.h
base=d2b5712ad97f7505233f340e18660627424e5e1fe4c33be68f8e34b51a479ab1
candidate=a9b7427faec6ab89664279d9d99e770f84913434b8ac3f933ea2e79bdb3f5cf4
printf '%s  %s\n' "$base" "input/$header" | sha256sum --check --quiet

for split in 22 5; do
    variant="$stage/split-$split"
    mkdir "$variant"
    cp -a --reflink=auto "$stage/input/." "$variant/"
    if [[ "$split" == 5 ]]; then
        patch -s -d "$variant/csrc/mc2/dispatch_ffn_combine/op_kernel" --fuzz=0 -p1 \
            <"$stage/fuseep-small-batch-epilogue-split.patch"
        printf '%s  %s\n' "$candidate" "$variant/$header" | sha256sum --check --quiet
    fi
    printf '%s\n' "$split" >active-split
    status=0
    timeout --kill-after=30 3600 docker run --rm --runtime runc --network none --cpus 6 --memory 20g \
        --label task=TASK-18 --label "task18.run=${stage##*/}-split-$split" \
        -e MAX_JOBS=4 -e OMP_NUM_THREADS=1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
        -v "$variant:$variant" -w "$variant/csrc" --entrypoint /bin/bash "$image" -c '
            set -eo pipefail
            source /usr/local/Ascend/cann-9.2.1/set_env.sh
            test "$(uname -m)" = aarch64
            command -v bisheng
            bash build.sh --pkg --ops=dispatch_ffn_combine --soc=ascend910_9391 -j4
        ' >"$stage/split-$split.log" 2>&1 || status=$?
    printf '%s\n' "$status" >"$stage/split-$split.exit"
    [[ "$status" == 0 ]] || exit "$status"
    find "$variant/csrc/build" -maxdepth 1 -type f -name 'cann-ops-transformer*.run' -print0 \
        | xargs -0r sha256sum >"$stage/split-$split-package.sha256"
    test -s "$stage/split-$split-package.sha256"
done
