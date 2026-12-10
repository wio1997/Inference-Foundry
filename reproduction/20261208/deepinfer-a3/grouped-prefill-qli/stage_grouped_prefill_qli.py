"""Stage the opt-in mode-3 change against the selected DeepInfer source."""

from hashlib import sha256
from pathlib import Path
import argparse


INDEXER_SHA256 = "70640fe334fa23d8132e53579abb20fe6a752102206f51c586e15c95d09bdbea"
LAUNCHER_SHA256 = "f70fe4c2f189661f3067350304fc15d5021179cc5b5fa1a0887afd529c1a056d"


def replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"Expected one source anchor: {anchor!r}")
    return source.replace(anchor, replacement, 1)


def stage_indexer(source, destination):
    assert sha256(source.read_bytes()).hexdigest() == INDEXER_SHA256
    code = source.read_text()
    import_anchor = "import vllm_ascend.vllm_ascend_C  # noqa: F401  # register the community operators\n"
    code = replace_once(code, import_anchor, import_anchor + "\nfrom . import grouped_prefill_qli\n")
    anchor = "    # QLI metadata sees each query as a one-token sequence and mask_mode=0;\n"
    code = replace_once(code, anchor, '''    group = None
    sample = None
    if mode == 3 and candidates is None and cu_q is None:
        group = grouped_prefill_qli.grouped_operations(
            key, tables, lengths, positions, gathered_offsets, metadata_cache,
            heads=heads, dim=dim, topk=topk, ratio=ratio, max_k=max_k,
        )
    if group is not None:
        grouped, grouped_candidates = grouped_prefill_qli.grouped_score(
            q, key, weights, q_scale, key_scale, topk, candidate_blocks, candidate_block_size, group,
        )
        sample = grouped_prefill_qli.shadow_bucket(group)
        if sample is None:
            logical = prepare_indexer_indices(grouped.squeeze(1), positions, ratio, offsets=gathered_offsets)
            return logical, grouped_candidates
''' + anchor)
    anchor = "    logical = prepare_indexer_indices(selected.squeeze(1), positions, ratio,\n"
    code = replace_once(code, anchor, '''    if sample is not None:
        grouped_prefill_qli.check_shadow(sample, group, grouped, selected)
''' + anchor)
    compile(code, str(destination), "exec")
    destination.write_text(code)


def stage_launcher(source, destination):
    assert sha256(source.read_bytes()).hexdigest() == LAUNCHER_SHA256
    code = source.read_text()
    anchor = '  "${prefill_mount[@]}" "${packed_mount[@]}" "${forward_mount[@]}" "${yoco_env[@]}" "${vote_mount[@]}" \\\n'
    mount = '  -e "DEEPINFER_TASK18_QLI_GROUPING=${DEEPINFER_TASK18_QLI_GROUPING:-off}" \\\n'
    code = replace_once(code, anchor, anchor + mount)
    anchor = "    exec python3 -u /benchmark-adapter/task18_deepinfer_pr285.py --model /model "
    preflight = '''    if [[ "$DEEPINFER_TASK18_QLI_GROUPING" == shadow || "$DEEPINFER_TASK18_QLI_GROUPING" == qualify ]]; then
        python3 -B - <<"QLI_SHADOW_PREFLIGHT"
import torch
from deepinfer import PLATFORM
from deepinfer.utils import allow_cuda_sync, forbid_cuda_sync

assert PLATFORM.is_ascend_910c
probe = torch.zeros((4,), dtype=torch.int32, device="npu")
with forbid_cuda_sync():
    mismatch = (probe != probe).any()
    with allow_cuda_sync():
        assert not mismatch.cpu().item()
print("DeepInfer grouped QLI shadow synchronization preflight passed", flush=True)
QLI_SHADOW_PREFLIGHT
    fi
'''
    code = replace_once(code, anchor, preflight + anchor)
    destination.write_text(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_indexer", type=Path)
    parser.add_argument("destination_indexer", type=Path)
    parser.add_argument("--source-launcher", type=Path)
    parser.add_argument("--destination-launcher", type=Path)
    args = parser.parse_args()
    stage_indexer(args.source_indexer, args.destination_indexer)
    if args.source_launcher is not None:
        stage_launcher(args.source_launcher, args.destination_launcher)
