#!/usr/bin/env python3
"""Check the shipped ACL runner's eligibility check for grouped verification."""

import json
import sys
from types import ModuleType, SimpleNamespace

import torch
import xllm.python as runtime

kernels = ModuleType("xllm.python.kernels")
runtime.kernels = kernels
sys.modules[kernels.__name__] = kernels

from xllm.python.model_executor.runners.decode_acl_graph import DecodeAclGraphMetadata, DecodeAclGraphRunner


def main():
    runner = DecodeAclGraphRunner.__new__(DecodeAclGraphRunner)
    runner._has_linear_cache = False
    runner._has_index_cache = False
    runner.attention_backend = SimpleNamespace(is_mla=False)
    metadata = SimpleNamespace(slot_mapping=torch.zeros(5, dtype=torch.int32))
    tokens = torch.arange(5, dtype=torch.int64)
    dummy_pages = torch.zeros(1, dtype=torch.int32)
    kv_seq_lens = torch.full((1,), 131, dtype=torch.int32)
    grouped = DecodeAclGraphMetadata(
        block_table=torch.tensor([[7, 9]], dtype=torch.int32),
        kv_seq_lens=kv_seq_lens,
        kv_seq_lens_host_values=[131],
        paged_kv_indptr=dummy_pages,
        paged_kv_indices=dummy_pages,
        paged_kv_last_page_len=dummy_pages,
        kv_cu_seq_lens=None,
        token_capacity_bucket=1,
    )
    try:
        runner._has_compatible_decode_metadata(tokens, metadata, grouped, grouped_tokens=True)
    except RuntimeError as error:
        reason = str(error)
        assert reason == "ACL graph decode input_ids must contain one token per metadata row"
    else:
        raise AssertionError("The frozen admission checks unexpectedly accepted a grouped verify block")
    print(json.dumps({
        "device_for_layout_check": "cpu",
        "verify_token_rows": tokens.numel(),
        "logical_request_rows": grouped.block_table.size(0),
        "upstream_eligibility_error": reason,
        "acl_capture_or_replay_executed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
