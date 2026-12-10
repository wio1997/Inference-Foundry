"""Check the installed tokenizer with the actual first 16 frozen cold 128K prompts."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

# Run the production text tokenizer in a CPU process without the optional NPU backend.
sys.modules["torch_npu"] = None
import torch

if hasattr(torch, "npu"):
    raise RuntimeError("The tokenizer fixture must run without the optional NPU backend")

from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.managers.async_dynamic_batch_tokenizer import AsyncDynamicbatchTokenizer


async def check(model, dataset, input_tokens):
    with dataset.open() as stream:
        prompts = [json.loads(next(stream))["question"] for _ in range(16)]
    assert all(isinstance(p, str) and p for p in prompts)
    tokenizer = get_tokenizer(str(model), tokenizer_mode="auto", trust_remote_code=True,
                              revision=None, tokenizer_backend="huggingface")
    tokenizer("Tokenizer warmup")
    per_batch = []

    def recorded_tokenize(value, **kwargs):
        per_batch.append(1 if isinstance(value, str) else len(value))
        return tokenizer(value, **kwargs)

    dynamic = AsyncDynamicbatchTokenizer(recorded_tokenize, max_batch_size=32, batch_wait_timeout_s=0.002)
    serial_times, dynamic_times = [], []
    expected_id_lists = None
    for name in ("serial", "dynamic", "dynamic", "serial"):
        start = perf_counter()
        if name == "serial":
            if getattr(tokenizer, "is_fast", False):
                observed = [tokenizer([prompt])["input_ids"][0] for prompt in prompts]
            else:
                observed = [tokenizer.encode(prompt) for prompt in prompts]
            serial_times.append(perf_counter() - start)
        else:
            rows = await asyncio.gather(*(dynamic.encode(prompt) for prompt in prompts))
            observed = [row["input_ids"] for row in rows]
            dynamic_times.append(perf_counter() - start)
        assert len(observed) == 16 and all(len(ids) == input_tokens for ids in observed)
        if expected_id_lists is None:
            expected_id_lists = observed
        elif expected_id_lists != observed:
            raise ValueError("Dynamic batching changed the real input token IDs")
    if max(per_batch) < 2:
        raise ValueError("Concurrent client texts did not exercise the dynamic batch path")
    return {
        "scope": "实际 tokenizer 和首波 16 条冻结文本的 CPU 夹具，时间不包含 HTTP 或设备前向。",
        "torch_npu_backend_loaded": False,
        "requests": len(prompts),
        "input_tokens_per_request": input_tokens,
        "exact_token_ids_for_all_texts": True,
        "tokenizer": type(tokenizer).__name__,
        "observed_dynamic_batch_sizes": per_batch,
        "serial_wall_s": serial_times,
        "dynamic_wall_s": dynamic_times,
        "serial_median_s": median(serial_times),
        "dynamic_median_s": median(dynamic_times),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input-tokens", type=int, choices=(131072, 262144), default=131072)
    args = parser.parse_args()
    result = asyncio.run(check(args.model, args.dataset, args.input_tokens))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
