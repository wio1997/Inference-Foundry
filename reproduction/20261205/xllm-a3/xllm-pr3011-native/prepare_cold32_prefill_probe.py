"""Use the pinned xLLM Prefill decision probe with the cold 32K filter."""

import argparse
from hashlib import sha256
from pathlib import Path
from runpy import run_path
import tempfile


HELPER_SHA256 = "6e5acbb18621ddd2b235d47043a9fd4940585f6731d8e9662081c612817af011"
REPLACEMENTS = {
    'std::getenv("XLLM_COLD256_PREFILL_TRACE")': 'std::getenv("XLLM_COLD32_PREFILL_TRACE")',
    "sequence.num_prompt_tokens() != 262144": "sequence.num_prompt_tokens() != 32768",
    "[cold256_prefill_trace]": "[cold32_prefill_trace]",
}


def prepare(source, output, reference_helper):
    if sha256(reference_helper.read_bytes()).hexdigest() != HELPER_SHA256:
        raise ValueError("Expected the pinned cold 256K instrumentation helper")
    previous = run_path(str(reference_helper))["prepare"]
    with tempfile.TemporaryDirectory(prefix="prefill32.", dir=output.parent) as work:
        diagnostic = Path(work) / "scheduler_policy.cpp"
        previous(source, diagnostic)
        code = diagnostic.read_text()
        for old, new in REPLACEMENTS.items():
            if code.count(old) != 1 or new in code:
                raise ValueError(f"Unexpected trace preimage for {old}")
            code = code.replace(old, new)
        with output.open("x") as stream:
            stream.write(code)
    return sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "reference_helper"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(prepare(args.source, args.output, args.reference_helper))
