#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(realpath -- "${1:?Private test directory required}")
source_tree=$(realpath -- "${2:?Pinned upstream source checkout required}")
pool=$(realpath -- "${3:?Shared device lock directory required}")
export TASK18_LEGACY_NPU_LOCK_DIR
TASK18_LEGACY_NPU_LOCK_DIR=$(realpath -- "${4:?Legacy device lock directory required}")
physical=${5:?Physical device required}
fixture=${6:-}
[[ "$physical" =~ ^[0-7]$ ]]
revision=583d5e69182c2958107360246f6301bc94045c0d
tree=874c35959cdcfbf8c838a9739dd833414cf5948b
image=sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c
cd "$stage"
source ./acquire_910c_node.sh
exec {guard}>packaged-tests.lock
flock -n "$guard"
[[ ! -e packaged-tests.exit ]]
finish() { local status=$?; printf '%s\n' "$status" >packaged-tests.exit.next; mv -- packaged-tests.exit.next packaged-tests.exit; }
trap finish EXIT
[[ $(cat package-stage/image-id.txt) == "$image" ]]
[[ $(cat package-stage/source-head.txt) == "$revision" && $(cat package-stage/source-tree.txt) == "$tree" ]]
[[ $(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$image") == "$image linux/arm64" ]]
(cd package-stage/package; sha256sum --strict --quiet -c ../package-files.sha256)
acquire_910c_node "$pool" "$stage/npu-before.txt" 1200 physical-device "$physical"
logical=$((2 * physical))
printf 'physical %s / logical %s\n' "$physical" "$logical" >selection.txt
name="task18-xllm-pr3011-test-${stage##*.}"
cleanup() {
    if [[ $(docker inspect --format '{{index .Config.Labels "task18.run"}}' "$name" 2>/dev/null || true) == "$name" ]]; then
        docker stop --time 10 "$name" >/dev/null || true
    fi
}
trap 'code=$?; cleanup; exit "$code"' INT TERM
mkdir -p ascend cache
fixture_mount=()
if [[ -n "$fixture" ]]; then
    fixture=$(realpath -- "$fixture")
    [[ -f "$fixture" && "$fixture" == "$stage/"* ]]
    fixture_mount=(-v "$fixture:/verified-source/tests/python/test_deepseek_v41_model.py:ro")
fi

timeout --kill-after=20 900 docker run --rm --name "$name" --runtime ascend \
    --network none --cpus 8 --memory 32g --security-opt seccomp=unconfined --ulimit core=0:0 \
    --label task=TASK-18 --label "task18.run=$name" -e "ASCEND_VISIBLE_DEVICES=$logical" \
    -e "EXPECTED_HEAD=$revision" -e "EXPECTED_TREE=$tree" -e TRITON_ASCEND_ARCH=Ascend910_9382 \
    -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 \
    -e OPENBLAS_NUM_THREADS=1 -e TRITON_CACHE_DIR=/work/cache -e ASCEND_PROCESS_LOG_PATH=/work/ascend \
    -v "$source_tree:/verified-source:ro" "${fixture_mount[@]}" -v "$stage/package-stage/package:/package:ro" \
    -v "$stage:/work" -w /work --entrypoint /bin/bash "$image" -lc '
        set -eo pipefail
        test "$(git -C /verified-source rev-parse HEAD)" = "$EXPECTED_HEAD"
        test "$(git -C /verified-source rev-parse "HEAD^{tree}")" = "$EXPECTED_TREE"
        source /usr/local/Ascend/cann/set_env.sh
        test "$CANN_VERSION" = 9.3.0
        python_site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        export LD_LIBRARY_PATH="/package/xllm:$python_site/torch/lib:$python_site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export PYTHONPATH="/package:/verified-source${PYTHONPATH:+:$PYTHONPATH}"
        export TRITON_BINARY_PATH=/package/xllm/triton_npu/binary
        export ASCEND_CUSTOM_OPP_PATH="/package/xllm_kernel/ascendc_opp/xllm_kernel${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        python3 -B - <<"PY"
from pathlib import Path
import torch
import torch_npu
import xllm
assert Path(xllm.__file__).is_relative_to("/package")
assert torch.npu.device_count() == 1 and torch.npu.get_device_name(0) == "Ascend910_9382"
PY
        exec python3 -B -m pytest --import-mode=importlib -q -p no:cacheprovider --basetemp=/work/pytest-tmp \
            --junitxml=/work/pytest.xml \
            /verified-source/tests/python/test_decode_acl_graph.py::test_fill_entry_refreshes_mega_moe_mask_in_place \
            /verified-source/tests/python/test_decode_acl_graph.py::test_dspark_dp_graph_uses_group_wide_complete_blocks \
            /verified-source/tests/python/test_decode_acl_graph.py::test_dspark_dp_graph_admits_an_idle_rank_full_block \
            /verified-source/tests/python/test_deepseek_v41_model.py::test_dspark_swa_context_graph_preserves_padding_and_matches_eager \
            /verified-source/tests/python/test_deepseek_v41_model.py::test_csa2_graph_metadata_reuses_tables_with_live_positions_and_lengths \
            /verified-source/tests/python/test_deepseek_v41_model.py::test_engram_initializes_from_checkpoint_tokenizer
    ' >packaged-tests.log 2>&1 || { code=$?; cleanup; exit "$code"; }
