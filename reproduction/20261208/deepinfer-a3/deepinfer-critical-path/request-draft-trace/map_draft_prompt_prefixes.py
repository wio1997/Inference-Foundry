"""Join the frozen client inputs to DeepInfer's exact token-prefix digests."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

from tokenizers import Tokenizer


def mapping(formal, trace, tokenizer_file):
    phase_raw = formal.read_bytes()
    phase = json.loads(phase_raw)
    request = phase["request"]
    shape = (request["phase"], request["successful"], request["output_tokens"], request["max_concurrency"])
    if shape != ("formal", 32, 1024, 16) or not (
        request["exact_actual_inputs_match_shared_dataset"] and phase["steady_activity_passed"]
    ):
        raise ValueError("Expected the verified 32-prompt formal window")
    trace_raw = trace.read_bytes()
    trace_data = json.loads(trace_raw)
    formal_sha = sha256(phase_raw).hexdigest()
    if trace_data["formal_validation_sha256"] != formal_sha:
        raise ValueError("The native counters bind a different formal input")
    traced = trace_data["requests"]
    prefixes = {row["prompt_token_prefix_sha256"] for row in traced}
    if len(traced) != 32 or len(prefixes) != 32 or not all(prefixes):
        raise ValueError("The native trace prefix identities are missing or ambiguous")

    directory = formal.parent.resolve(strict=True)
    detail = (directory / request["details"]).resolve(strict=True)
    detail.relative_to(directory)
    payload = detail.read_bytes()
    if sha256(payload).hexdigest() != request["details_sha256"]:
        raise ValueError("The client details file changed")
    rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
    prompts = [row["input"] for row in rows]
    if len(prompts) != 32 or not all(isinstance(prompt, str) for prompt in prompts):
        raise ValueError("The frozen prompt data are not a 32-request text workload")
    identities = [sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest() for value in prompts]
    if len(set(identities)) != 32:
        raise ValueError("The client prompt identities are ambiguous")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    results, diagnostics = [], []
    for special_tokens in (False, True):
        encodings = tokenizer.encode_batch(prompts, add_special_tokens=special_tokens)
        counts = [len(encoded.ids) for encoded in encodings]
        observed = []
        for encoded in encodings:
            tokens = encoded.ids[:128]
            observed.append(sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest())
        joinable = sum(digest in prefixes for digest in observed)
        diagnostics.append({"add_special_tokens": special_tokens, "matching_prefixes": joinable,
                            "exact_input_lengths": sum(n == request["input_tokens"] for n in counts)})
        if joinable == 32 and len(set(observed)) == 32 and all(n == request["input_tokens"] for n in counts):
            results.append((special_tokens, dict(zip(identities, observed))))
    if not results or any(row[1] != results[0][1] for row in results):
        raise ValueError(f"No unique full-length token prefix mapping: {diagnostics}")
    return {
        "scope": "Client and native requests are joined by an exact first-128-input-token digest. The map does not depend on completion clocks.",
        "formal_sha256": formal_sha,
        "trace_sha256": sha256(trace_raw).hexdigest(),
        "tokenizer_sha256": sha256(tokenizer_file.read_bytes()).hexdigest(),
        "input_tokens": request["input_tokens"],
        "matching_encoding_options": [mode for mode, _ in results],
        "encoding_checks": diagnostics,
        "client_input_to_token_prefix_sha256": results[0][1],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("formal", "trace", "tokenizer_file"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(mapping(**vars(args)), indent=2))
