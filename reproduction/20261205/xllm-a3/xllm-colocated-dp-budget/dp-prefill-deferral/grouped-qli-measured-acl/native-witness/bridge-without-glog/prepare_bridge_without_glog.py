"""Use Torch checks in the existing attention bridge and drop its glog dependency."""

import argparse
import hashlib
from pathlib import Path


HEADER_SHA = "3aac2293e953e1dd00fe0a7ac8948c45e5414da5dc82b43db4157b8d4e65d5c7"
BUILD_SHA = "85e51040094d56af613eeadb18ecddb6bdd880c3e9bd34b83bb8b6768921e03e"


def update(path, expected, edits):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected bridge preimage for {path.name}")
    source = data.decode()
    for original, replacement in edits:
        if source.count(original) != 1:
            raise ValueError(f"Expected one exact anchor in {path.name}")
        source = source.replace(original, replacement, 1)
    path.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    header = args.stage / "native-source/csrc/npu/ascendc_api.h"
    update(header, HEADER_SHA, (
        ("#include <glog/logging.h>", "#include <c10/util/Exception.h>"),
        ("    CHECK(dladdr(reinterpret_cast<const void*>(&find_ascendc_api), &binding));",
         """    TORCH_CHECK(dladdr(reinterpret_cast<const void*>(&find_ascendc_api), &binding),
                "Could not locate the xLLM attention bridge");"""),
        ('    CHECK(handle) << path << ": " << dlerror();',
         """    TORCH_CHECK(handle != nullptr, "Could not load ", path.string(), ": ", dlerror());"""),
        ('  CHECK(api.launch && api.workspace) << launch_name << " in xllm-kernel OPP";',
         """  TORCH_CHECK(api.launch && api.workspace,
              "Could not find ", launch_name, " and ", workspace_name, " in xllm-kernel OPP");"""),
    ))
    build = args.stage / "compile_xllm_v41_attention_binding.py"
    update(build, BUILD_SHA, (('["-ldl", "-lglog", "-L"', '["-ldl", "-L"'),))
    compile(build.read_text(), build.name, "exec")
