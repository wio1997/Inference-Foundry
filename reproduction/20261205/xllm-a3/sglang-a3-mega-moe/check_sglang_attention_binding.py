"""Check the pinned SGLang attention extension's ABI without using an NPU."""

import ctypes
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import torch
import torch_npu


DONOR_APIS = (
    "aclnnVllmAscendQuantLightningIndexerV2",
    "aclnnVllmAscendQuantLightningIndexerV2Metadata",
    "aclnnSparseFlashMla",
    "aclnnSparseFlashMlaMetadata",
)
NAMES = ("qli", "qli_metadata", "sparse", "sparse_metadata")


class DlInfo(ctypes.Structure):
    _fields_ = [
        ("filename", ctypes.c_char_p),
        ("base", ctypes.c_void_p),
        ("symbol", ctypes.c_char_p),
        ("address", ctypes.c_void_p),
    ]


def owner_of(address):
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    dladdr.restype = ctypes.c_int
    info = DlInfo()
    if not address or not dladdr(address, ctypes.byref(info)):
        raise RuntimeError("Could not identify the loaded operator API")
    return Path(os.fsdecode(info.filename)).resolve()


def fingerprint(value):
    raw = value.cpu().contiguous()
    return {"shape": list(raw.shape), "sha256": sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest()}


def exercise_attention():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    assert torch.npu.get_device_name(0).startswith("Ascend910_93")
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(660291)
    ops = torch.ops.sglang_v41_a3_g4

    rows, keys, candidate_width, block_rows = 32, 17411, 128, 128
    pages = (keys + block_rows - 1) // block_rows
    candidate_ids = torch.arange(candidate_width, dtype=torch.int32).reshape(1, 1, -1).repeat(rows, 1, 1).npu()
    block_table = torch.randperm(pages, generator=generator).int().reshape(1, -1).npu()
    query = torch.randint(-32, 33, (rows, 32, 128), dtype=torch.int8, generator=generator).npu()
    key = torch.randint(-32, 33, (pages, block_rows, 1, 128), dtype=torch.int8, generator=generator).npu()
    query_scales = (0.04 + torch.rand((rows, 32), generator=generator) * 0.01).half().npu()
    key_scales = (0.04 + torch.rand((pages, block_rows, 1), generator=generator) * 0.01).half().npu()
    weights = (torch.randn((rows, 32), generator=generator) * 0.04).half().npu()
    cu = torch.tensor([0, rows], dtype=torch.int32, device="npu")
    lengths = torch.tensor([keys], dtype=torch.int32, device="npu")
    qli_meta = ops.qli_metadata(
        32, 1, 128, 512, 2, cu_seqlens_q=cu, seqused_k=lengths, batch_size=1,
        max_seqlen_q=rows, max_seqlen_k=keys, layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
    )
    indices, scores, _ = ops.qli(
        query, key, weights, query_scales, key_scales, 512, 2, block_table=block_table,
        metadata=qli_meta, candidate_topk_index=candidate_ids, candidate_mode=2,
        candidate_topk_blocks=candidate_width, candidate_block_size=8,
        cu_seqlens_q=cu, seqused_k=lengths, max_seqlen_q=rows,
        layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
    )
    live_indices = indices[indices >= 0]
    assert live_indices.numel() > 0 and live_indices.max().item() < keys
    assert torch.isfinite(scores).all().item()

    rows, heads, width, keys = 5, 16, 512, 256
    query = (torch.randn((rows, heads, width), generator=generator) * 0.2).bfloat16().npu()
    kv = (torch.randn((2, block_rows, 1, width), generator=generator) * 0.2).bfloat16().npu()
    cu = torch.tensor([0, rows], dtype=torch.int32, device="npu")
    lengths = torch.tensor([keys], dtype=torch.int32, device="npu")
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device="npu")
    sparse_meta = ops.sparse_metadata(
        heads, 1, width, cu_seqlens_q=cu, seqused_ori_kv=lengths, batch_size=1,
        max_seqlen_q=rows, max_seqlen_ori_kv=keys, max_seqlen_cmp_kv=0,
        cmp_ratio=0, ori_mask_mode=4, cmp_mask_mode=0, ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND", has_ori_kv=True, has_cmp_kv=False,
    )
    attention, _ = ops.sparse(
        query, ori_kv=kv, ori_block_table=block_table, cu_seqlens_q=cu,
        seqused_ori_kv=lengths, sinks=torch.zeros(heads, dtype=torch.float32, device="npu"),
        metadata=sparse_meta, softmax_scale=width ** -0.5,
        cmp_ratio=0, ori_mask_mode=4, cmp_mask_mode=0, ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND",
    )
    torch.npu.synchronize()
    assert torch.isfinite(attention).all().item() and attention.count_nonzero().item()
    return {
        "qli_indices": fingerprint(indices),
        "qli_scores": fingerprint(scores),
        "sparse_output": fingerprint(attention),
    }


def main():
    assert torch.__version__ == "2.13.0+cpu" and version("torch-npu") == "2.13.0"
    device = sys.argv[1] == "device"
    if not device:
        assert not any(p.name.removeprefix("davinci").isdigit() for p in Path("/dev").glob("davinci*"))
    extension = Path(os.environ["SGLANG_V41_CANDIDATE_EXTENSION"]).resolve()
    provider = Path(os.environ["SGLANG_V41_A3_OPAPI_LIBRARY"]).resolve()
    digest = sha256(extension.read_bytes()).hexdigest()
    assert digest == "601ae0f13cc8f9326d0ac8c450d72cfdbc48d6b1074b28a4c61f101d46120b32"
    provider_digest = sha256(provider.read_bytes()).hexdigest()
    assert provider_digest == "327bf0843aecc1cdea1633ac2131fcdd5ad9fe7e7a06bd7f985fbe1bcfd1d74a"
    torch.ops.load_library(str(extension))
    schemas = {}
    for name in NAMES:
        operation = f"sglang_v41_a3_g4::{name}"
        assert torch._C._dispatch_has_kernel_for_dispatch_key(operation, "PrivateUse1")
        schemas[name] = str(torch._C._dispatch_find_schema_or_throw(operation, "").schema())

    donor = ctypes.CDLL(str(provider), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    resolve = ctypes.CDLL(str(extension)).sglang_v41_a3_resolve_symbol
    resolve.argtypes = [ctypes.c_char_p]
    resolve.restype = ctypes.c_void_p
    donor_owners = {}
    for base_name in DONOR_APIS:
        for symbol in (base_name, base_name + "GetWorkspaceSize"):
            assert getattr(donor, symbol) is not None
            assert owner_of(resolve(symbol.encode())) == provider
            donor_owners[symbol] = provider.name
    toolkit = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    descriptor_owner = owner_of(resolve(b"aclCreateTensor"))
    assert descriptor_owner.is_relative_to(toolkit)
    maps = Path("/proc/self/maps").read_text()
    if "9.3.0.P256" in toolkit.name:
        assert "/cann-9.2.0/" not in maps
    result = {
        "scope": "One logical 910C device, direct attention call numerics" if device
        else "CPU import, dispatch registration and symbol ownership only",
        "extension_sha256": digest,
        "provider_sha256": provider_digest,
        "toolkit": toolkit.name,
        "descriptor_owner": descriptor_owner.name,
        "donor_owners": donor_owners,
        "schemas": schemas,
    }
    if device:
        result["device_outputs"] = exercise_attention()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
