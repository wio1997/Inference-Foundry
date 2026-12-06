"""Run a matched 32K generated archive-retrieval set through DeepInfer."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import re
import sys
from threading import Barrier
from urllib.request import Request, urlopen

from tokenizers import Tokenizer


INPUT_TOKENS = 32768
CONCURRENCY = 16
MODEL = "Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8"
URL = "http://127.0.0.1:18538/v1/completions"
# Match the official DeepSeek-V4.1 single-user chat encoding.
CHAT_USER = "<｜begin▁of▁sentence｜><｜User｜>"
CHAT_ASSISTANT = "<｜Assistant｜></think>"
CODE = re.compile(r"\b[A-Z]{3}-[0-9]{4}\b")


def cases(tokenizer):
    out = []
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    for slot in range(CONCURRENCY):
        rng = random.Random(71804 + slot)
        tag = f"CATALOG-{rng.randrange(100000, 999999)}"
        code = f"{''.join(rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ') for _ in range(3))}-{rng.randrange(1000, 9999)}"
        decoy = f"{''.join(rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ') for _ in range(3))}-{rng.randrange(1000, 9999)}"
        if decoy == code:
            decoy = "ZZZ-0000"
        prefix = encode(CHAT_USER + f"Audit {slot}: use only the exact requested catalogue. The archive follows.\n")
        note = encode(f"\nVerified record for exact catalogue {tag}. Its access code is {code}.\n")
        other = encode(f"\nRecord for different catalogue {tag}-ALT. Its access code is {decoy}.\n")
        suffix = encode(f"\nThe archive is complete. Which access code belongs to exact catalogue {tag}? Output only the code." + CHAT_ASSISTANT)
        pad = encode(f"\nWorkshop register {slot}: pencils, paper, numbered cabinets, folding tables, copper washers.\n")
        if not pad:
            raise ValueError("Tokenizer produced no filler tokens")
        def fill(n):
            return (pad * ((n + len(pad) - 1) // len(pad)))[:n]

        position = (1024, 8192, 16384, 28672)[slot // 4]
        first_gap = position - len(prefix)
        last_gap = INPUT_TOKENS - position - len(note) - len(other) - len(suffix)
        assert min(first_gap, last_gap) > 0
        ids = prefix + fill(first_gap) + note + other + fill(last_gap) + suffix
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        assert decoded.startswith(CHAT_USER) and decoded.endswith(CHAT_ASSISTANT)
        assert len(ids) == INPUT_TOKENS
        assert decoded.count(code) == 1 and decoded.count(decoy) == 1
        assert tag in decoded
        fingerprint = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        out.append((slot, position, ids, code, fingerprint))
    assert len({r[4] for r in out}) == CONCURRENCY
    return out


def short_controls(tokenizer):
    positives = []
    for slot, (catalogue, code) in enumerate((("718418", "QML-8156"), ("541821", "KRF-4917"))):
        content = f"Exact catalogue CATALOG-{catalogue} has access code {code}. Reply with only its access code."
        ids = tokenizer.encode(CHAT_USER + content + CHAT_ASSISTANT, add_special_tokens=False).ids
        fingerprint = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        positives.append((slot, 0, ids, code, fingerprint))
    return positives


def evaluate(rows):
    concurrency = len(rows)
    barrier = Barrier(concurrency, timeout=60)
    def one(row):
        slot, position, ids, answer, digest = row
        payload = {"model": MODEL, "prompt": ids, "temperature": 0, "max_tokens": 64, "stream": False}
        req = Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        barrier.wait()
        with urlopen(req, timeout=900) as response:
            output = json.load(response)
        usage = output["usage"]
        assert usage["prompt_tokens"] == len(ids) and 0 < usage["completion_tokens"] <= 64
        result = output["choices"][0]
        rendered = result["text"]
        matches = CODE.findall(rendered)
        return {"slot":slot,"needle_start_token":position,"input_fingerprint":digest,
                "rendered_fingerprint":hashlib.sha256(rendered.encode()).hexdigest(),
                "retrieved_only_expected_code":matches == [answer],
                "exact_rendered_answer":rendered.strip() == answer,
                "prompt_tokens":usage["prompt_tokens"],"generated_tokens":usage["completion_tokens"]}

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one,rows))


if __name__ == "__main__":
    tokenizer = Tokenizer.from_file("/model/tokenizer.json")
    rows = cases(tokenizer)
    if sys.argv[1] == "validate-inputs":
        assert len({tuple(row[2][:128]) for row in rows}) == len(rows)
        print(json.dumps({"prompts": len(rows), "all_input_tokens": INPUT_TOKENS,
                          "needle_positions": sorted({row[1] for row in rows})}))
        sys.exit(0)
    control_results = evaluate(short_controls(tokenizer))
    responses = evaluate(rows)
    print(json.dumps({"variant": sys.argv[1], "input_tokens": INPUT_TOKENS, "concurrency": CONCURRENCY,
                      "prompt_encoding": "deepseek-v4.1-chat", "short_controls": control_results,
                     "diagnostic_only": True, "cases": responses}, indent=2))
