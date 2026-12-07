"""Bind xLLM QLI to the reference provider after verifying the C calling types."""

import argparse
import hashlib
import json
from pathlib import Path
import re


SOURCE_SHA = "0e0201ca70421a934fb61baf87425840c4f26d824b2b8a5d90325eb18fd3d547"
PROVIDER_SHA = "327bf0843aecc1cdea1633ac2131fcdd5ad9fe7e7a06bd7f985fbe1bcfd1d74a"
FUNCTIONS = (
    ("aclnnXllmKernelQuantLightningIndexerV2Va", "aclnnVllmAscendQuantLightningIndexerV2"),
    ("aclnnXllmKernelQuantLightningIndexerV2MetadataVa", "aclnnVllmAscendQuantLightningIndexerV2Metadata"),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameters(header, symbol):
    text = header.read_text()
    match = re.search(rf"\baclnnStatus\s+{symbol}\s*\((.*?)\)\s*;", text, re.S)
    if match is None:
        raise ValueError(f"Missing C declaration: {symbol}")
    types = []
    for argument in match[1].split(","):
        kind = re.sub(r"[A-Za-z_]\w*\s*$", "", argument).split()
        types.append("".join(kind))
    return types


def prepare(stage):
    native = stage / "native-source/csrc/npu/v41_quant_indexer.cpp"
    binding = stage / "native-build"
    original = binding / "ascendc_opp/xllm_kernel/op_api/include"
    reference = binding / "qli_reference/op_api/include/aclnnop"
    library = binding / "qli_reference/op_api/lib/libsglang_v41_a3_opapi.so"
    if digest(native) != SOURCE_SHA or digest(library) != PROVIDER_SHA:
        raise ValueError("Expected the measured QLI source and reference provider")
    reports = []
    for index, (old, new) in enumerate(FUNCTIONS):
        if index == 0:
            left = original / "aclnn_xllm_kernel_quant_lightning_indexer_v2_va.h"
            right = reference / "aclnn_vllm_ascend_quant_lightning_indexer_v2.h"
        else:
            left = original / "aclnn_xllm_kernel_quant_lightning_indexer_v2_metadata_va.h"
            right = reference / "aclnn_quant_lightning_indexer_v2_metadata.h"
        for suffix in ("", "GetWorkspaceSize"):
            a, b = parameters(left, old + suffix), parameters(right, new + suffix)
            if a != b:
                raise ValueError(f"QLI C ABI mismatch: {old}{suffix}")
            reports.append({"framework_symbol": old + suffix, "provider_symbol": new + suffix, "types": a})

    source = native.read_text()
    anchor = "const auto& indexer_apis() {"
    loader = """AscendcApi reference_qli_api(const char* launch_name, const char* workspace_name) {
  static void* const handle = [] {
    Dl_info binding{};
    TORCH_CHECK(dladdr(reinterpret_cast<const void*>(&reference_qli_api), &binding),
                "Could not locate the QLI bridge");
    const auto path = std::filesystem::path(binding.dli_fname).parent_path() /
                      "qli_reference/op_api/lib/libsglang_v41_a3_opapi.so";
    void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(library != nullptr, "Could not load reference QLI: ", dlerror());
    return library;
  }();
  AscendcApi api{dlsym(handle, launch_name), dlsym(handle, workspace_name)};
  TORCH_CHECK(api.launch && api.workspace, "Missing reference QLI symbol: ", launch_name);
  return api;
}

"""
    if source.count(anchor) != 1:
        raise ValueError("Expected one QLI registration block")
    source = source.replace(anchor, loader + anchor, 1)
    # Retain the names used by EXEC_NPU_CMD_EXT; only the resolved symbols change.
    for old, new in FUNCTIONS:
        api_pattern = rf'load_ascendc_api\(\s*"{old}",\s*"{old}(?:Get|Get"\s*")WorkspaceSize"\)'
        replacement = f'reference_qli_api("{new}", "{new}GetWorkspaceSize")'
        source, count = re.subn(api_pattern, lambda _: replacement, source)
        if count != 1:
            raise ValueError(f"Expected one provider symbol lookup for {old}")
    native.write_text(source)
    return {"reference_provider_sha256": PROVIDER_SHA, "registered_abi_checks": reports,
            "modified_qli_source_sha256": digest(native)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    print(json.dumps(prepare(cli.parse_args().stage), indent=2))
