#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath -- "$1")
acl=$(realpath -- "$2")
scheduler=$(realpath -- "$3")
stage=$(realpath -- "$4")
cd -- "$stage"
alias_path="$root/source-input/source"
build="$alias_path/build/cmake.linux-aarch64-cpython-312"
baseline_package=$(cat "$acl/package-ready.txt")
test "$baseline_package" = "$acl/source/build/lib.linux-aarch64-cpython-312"
package="$alias_path${baseline_package#"$acl/source"}"
receipt="$scheduler/engine-build.json"

finish() {
    local rc=$?
    printf '%s\n' "$rc" >build.exit.next
    mv -f build.exit.next build.exit
}
trap finish EXIT

test "$(cat "$scheduler/build.exit")" = 0
python3 - "$receipt" "$acl/source/build/cmake.linux-aarch64-cpython-312" "$baseline_package/xllm/xllm" <<'PYTHON'
from hashlib import sha256
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
assert data["explicit_acl_trial_marker_verified"]
build = Path(sys.argv[2])
for key, path in (
    ("working_acl_baseline_sha256", Path(sys.argv[3])),
    ("common_archive_sha256", build / "xllm/core/common/libcommon.a"),
    ("runtime_archive_sha256", build / "xllm/core/runtime/libruntime.a"),
    ("speculative_archive_sha256", build / "xllm/core/framework/speculative/libspeculative.a"),
):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == data[key], key
PYTHON
for entry in \
    '6f6ca935f8cfbbaee6112bc0bfda5d8ec957d94b1979c80ae39831d714514195 xllm/core/framework/speculative/draft_extend_input.cpp' \
    '3858501c2838708a4722f2556e9934787246422d662c6ae1289aae9d89939dba xllm/core/framework/speculative/draft_extend_input.h' \
    '4c1653be62afb261cfa50346c208682b5251829fc668fd980957f9be492d40ad xllm/core/runtime/llm_worker_impl.cpp'; do
    read -r sha relative <<<"$entry"
    printf '%s  %s\n' "$sha" "$acl/source/$relative" | sha256sum --check --quiet
done
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
timeout --kill-after=15 1200 docker run --rm --runtime runc --network none --cpus 4 --memory 48g \
    --security-opt seccomp=unconfined --ulimit core=0:0 --label task=TASK-18 \
    -e ASCEND_COMPUTE_UNIT=ascend910_93 -e ASCEND_VISIBLE_DEVICES=void \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e CCACHE_DISABLE=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/stage \
    -v "$root:$root:ro" -v "$acl/source:$alias_path:ro" -v "$scheduler:/scheduler:ro" -v "$stage:/stage" \
    -v "$stage/draft_extend_input.h:$alias_path/xllm/core/framework/speculative/draft_extend_input.h:ro" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -w "$alias_path" --entrypoint /bin/bash "$image" -lc '
        set -eo pipefail
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        headers="$site/torch_npu/include/torch_npu"
        test -s "$headers/csrc/libs/torch_npu.h"
        if [[ ! -e "$headers/torch_npu.h" ]]; then ln -s csrc/libs/torch_npu.h "$headers/torch_npu.h"; fi
        export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$site/torch/lib:$site/torch_npu/lib:$2/xllm:$2/xllm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        target="$2/xllm/xllm"
        python3 /stage/run_dpspark_context_probe.py "$1" "$target" /stage
        python3 /stage/link_dpspark_fallback_candidate.py "$1" "$target" /stage /scheduler /stage >/stage/engine-build.json
        LC_ALL=C grep -aFq "DeepSeek-V4.1 DSpark requires one explicit trial mode." /stage/xllm
        rc=0
        LC_ALL=C grep -aFq "DeepSeek-V4.1 does not support speculative decoding: grouped KV" /stage/xllm || rc=$?
        test "$rc" = 1
        rc=0
        /stage/xllm --help >/stage/xllm-help.txt 2>&1 || rc=$?
        ((rc == 0 || rc == 1))
        grep -q disable_graph_warmup /stage/xllm-help.txt
    ' fallback "$build" "$package"
