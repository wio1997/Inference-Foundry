"""Make a diagnostic-only bridge with controlled Sparse MLA output initialization."""

import argparse
import hashlib
from pathlib import Path


SOURCE_SHA256 = "616fdff2146d9d721caffd86221b68b242eed847a4dc1154559b5adab23c191c"


def prepare(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the pinned Sparse MLA bridge preimage")
    before = raw.decode()
    # The test changes only the existing output allocation. The native API,
    # metadata, tensors and workspace path retain their prior arguments.
    allocation = "  auto output = torch::empty_like(q);\n"
    replacement = """  auto output = torch::empty_like(q);
  if (const char* mode = std::getenv("TASK18_SMLA_OUTPUT_INIT")) {
    const std::string_view init(mode);
    TORCH_CHECK(init == "zero" || init == "poison", "Unknown attention output initialization");
    output.fill_(init == "zero" ? 0.0 : 0.3125);
  }
"""
    if before.count(allocation) != 1:
        raise ValueError("Expected exactly one attention allocation")
    text = "#include <cstdlib>\n#include <string_view>\n" + before.replace(allocation, replacement, 1)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    args.source.write_text(prepare(args.source))
