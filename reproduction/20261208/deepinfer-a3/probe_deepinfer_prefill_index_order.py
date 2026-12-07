"""Separate explicit-index order from duplicate rows in native A3 Prefill MLA."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu  # noqa: F401 - install the NPU device bindings

from probe_deepinfer_prefill_native_smla import case, load_module, native_full_rows, oracle, timing


@torch.inference_mode()
def measure(source):
    assert torch.npu.device_count() == 1
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    import vllm_ascend.vllm_ascend_C  # noqa: F401 - register the native MLA operators

    load_module('deepinfer.ascend_910c.ops.mqa_metadata', source / 'mqa_metadata.py')
    prefill = load_module('attention_prefill', source / 'attention_prefill.py')
    cases = []
    for rows, keys in ((512, 16384), (2048, 65536)):
        q, k, ids, scale, sink, _ = case(rows, 64, 640, keys, False, 'npu:0', 1266, sorted_unique=True)
        src = ids.cpu()
        generator = torch.Generator().manual_seed(2387)
        order = torch.rand(src.shape, generator=generator).argsort(dim=-1)
        permute = src.gather(-1, order)
        assert torch.equal(permute.sort(dim=-1).values, src) and not torch.equal(permute, src)
        duplicate = src.clone()
        duplicate[..., 1] = duplicate[..., 0]
        assert torch.equal(duplicate.sort(dim=-1).values, duplicate)
        pick = [0, rows // 2, rows - 1]
        no_duplicates_reference = None
        for name, raw_ids in (('sorted_unique', src), ('permuted_unique', permute), ('sorted_with_duplicate', duplicate)):
            arg_ids = raw_ids.to(q.device)
            args = q, k, arg_ids, scale, sink
            expected, expected_lse = oracle(q[pick], k, arg_ids[pick], scale, sink, None)
            native, native_lse = native_full_rows(*args)
            current, _, _ = prefill.flash_mla_sparse_fwd(q, k, arg_ids, scale, attn_sink=sink)
            native = native.cpu().float()
            current = current.cpu().float()
            if name == 'sorted_unique':
                no_duplicates_reference = native
            cases.append({
                'rows': rows, 'key_rows': keys, 'index_case': name,
                'native_max_abs_error_vs_sampled_fp32_oracle': (native[pick] - expected).abs().max().item(),
                'triton_max_abs_error_vs_sampled_fp32_oracle': (current[pick] - expected).abs().max().item(),
                'native_lse_max_abs_error_vs_sampled_fp32_oracle': (native_lse.cpu()[pick] - expected_lse).abs().max().item(),
                'max_native_output_change_vs_sorted_unique': (native - no_duplicates_reference).abs().max().item(),
                'native_median_ms': median(timing(native_full_rows, args, 3)),
            })
    return {'scope': 'Native explicit-index BF16 MLA. All timing includes Python dispatch and metadata handling. Duplicate cases change membership multiplicity. No production use.',
            'cases': cases}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(measure(args.source), indent=2) + '\n')
