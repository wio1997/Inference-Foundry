"""Compare delivery latency for the frozen long prompts on the serving image's CPU."""

import argparse
import asyncio
import hashlib
import json
import sys
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter


INPUT_TOKENS = 262144
DATASET_SHA = "96800fc0904f5bee2cd90bd9f9ae9ad934123eeef616c52a0b2cd303a67becaf"


def load_tokenizer(model):
    from sglang.srt.hf_transformers import get_tokenizer

    return get_tokenizer(str(model), tokenizer_mode="auto", trust_remote_code=True)


def input_ids(tokenizer, prompt):
    if not getattr(tokenizer, "is_fast", False):
        return tokenizer.encode(prompt)
    return tokenizer([prompt])["input_ids"][0]


def offsets_free_ids(tokenizer, prompt):
    backend = tokenizer.backend_tokenizer
    assert backend.padding is None and backend.truncation is None
    assert backend.encode_special_tokens == tokenizer.split_special_tokens
    return backend.encode_batch_fast([prompt], add_special_tokens=True)[0].ids


async def collect(prompts, encode):
    async def stamp(prompt):
        ids = await encode(prompt)
        return ids, perf_counter() - begun

    begun = perf_counter()
    first = asyncio.create_task(stamp(prompts[0]))
    await asyncio.sleep(0.02)
    return await asyncio.gather(first, *(stamp(prompt) for prompt in prompts[1:]))


async def serial(tokenizer, prompts, encode_ids=input_ids):
    async def encode(prompt):
        return encode_ids(tokenizer, prompt)

    return await collect(prompts, encode)


async def dynamic(tokenizer, prompts):
    from sglang.srt.managers.async_dynamic_batch_tokenizer import AsyncDynamicbatchTokenizer

    pool = AsyncDynamicbatchTokenizer(tokenizer)

    async def encode(prompt):
        return (await pool.encode(prompt))["input_ids"]

    try:
        return await collect(prompts, encode)
    finally:
        pool._batcher_task.cancel()
        await asyncio.gather(pool._batcher_task, return_exceptions=True)
        pool._executor.shutdown()


async def independent(tokenizers, prompts):
    with ThreadPoolExecutor(max_workers=len(tokenizers)) as executor:
        queue = asyncio.Queue()
        for tokenizer in tokenizers:
            queue.put_nowait(tokenizer)

        async def encode(prompt):
            tokenizer = await queue.get()
            try:
                return await asyncio.get_running_loop().run_in_executor(executor, input_ids, tokenizer, prompt)
            finally:
                queue.put_nowait(tokenizer)

        return await collect(prompts, encode)


def ordered_delivery(times):
    # If the router must preserve submission order, later completions wait
    # only for preceding prompts, independently of the worker assignment.
    return [max(times[:i]) for i in range(1, len(times) + 1)]


def audit(model, dataset, repeats, offsets_only=False):
    raw = dataset.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DATASET_SHA
    requests = list(map(json.loads, raw.splitlines()))
    assert len(requests) == 32 and all(r["input_tokens"] == INPUT_TOKENS for r in requests)
    prompts = [r["question"] for r in requests[:16]]
    models = [load_tokenizer(model) for _ in range(1 if offsets_only else 4)]
    for tokenizer, text in zip(models, prompts):
        input_ids(tokenizer, text)
    arms = {"serial": lambda: serial(models[0], prompts)}
    if offsets_only:
        assert type(models[0]).__name__ == "TokenizersBackend"
        arms["serial_without_offsets"] = lambda: serial(models[0], prompts, offsets_free_ids)
    else:
        arms.update({
            "dynamic": lambda: dynamic(models[0], prompts),
            "independent_2": lambda: independent(models[:2], prompts),
            "independent_4": lambda: independent(models, prompts),
        })
    reference = None
    results = {name: [] for name in arms}
    names = list(arms)
    for sample in range(repeats):
        pivot = sample % len(names)
        for name in names[pivot:] + names[:pivot]:
            rows = asyncio.run(arms[name]())
            assert len(rows) == 16 and all(len(ids) == INPUT_TOKENS for ids, _ in rows)
            fingerprints = [hashlib.sha256(array("I", ids).tobytes()).hexdigest() for ids, _ in rows]
            if reference is None:
                reference = fingerprints
            assert fingerprints == reference, f"{name} changed token IDs"
            ordered = ordered_delivery([t for _, t in rows])
            results[name].append({"first_s": ordered[0], "first_four_s": ordered[3], "all_s": ordered[-1]})
    medians = {name: {key: median(run[key] for run in runs) for key in runs[0]}
               for name, runs in results.items()}
    return {"scope": "CPU in the serving image with no model execution. First 16 frozen prompts in file order; prompt 0 is submitted 20 ms earlier. Reported completion assumes preserving submission order.",
            "input_tokens": INPUT_TOKENS, "dataset_sha256": DATASET_SHA,
            "tokenizer_type": type(models[0]).__name__, "fast_tokenizer": bool(getattr(models[0], "is_fast", False)),
            "matched_token_id_fingerprints": len(reference), "token_ids_sha256": reference,
            "seconds": results, "median_seconds": medians}


if __name__ == "__main__":
    # The serving image's optional NPU backend is absent in this CPU probe.
    # Prevent Transformers from importing it while loading unrelated configs.
    sys.modules["torch_npu"] = None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--repeats", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--offsets-only", action="store_true")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
