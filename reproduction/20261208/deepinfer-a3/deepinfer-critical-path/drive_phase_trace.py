"""Drive a representative cold 128K wave and check both phase trace receipts."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys
from threading import Barrier
from urllib.request import build_opener, ProxyHandler, Request


INPUT_TOKENS = 131072
OUTPUT_TOKENS = 128
CONCURRENCY = 16
MODEL = "Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8"


def request_one(item, barrier, url):
    data = json.dumps({"model": MODEL, "prompt": item["question"], "stream": True,
                       "stream_options": {"include_usage": True}, "max_tokens": OUTPUT_TOKENS,
                       "min_tokens": OUTPUT_TOKENS, "ignore_eos": True, "temperature": 0}).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    barrier.wait(timeout=60)
    usage, done = None, False
    with build_opener(ProxyHandler({})).open(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            message = line[5:].strip()
            if message == b"[DONE]":
                done = True
                break
            event = json.loads(message)
            if event.get("usage") is not None:
                usage = event["usage"]
    if not done or usage is None or (usage["prompt_tokens"], usage["completion_tokens"]) != (
            INPUT_TOKENS, OUTPUT_TOKENS):
        raise RuntimeError("The diagnostic completion did not match the intended token counts")
    return {"request_id": item["request_id"], "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"]}


def main(dataset, directory, url):
    with dataset.open() as stream:
        rows = [json.loads(line) for line in islice(stream, CONCURRENCY)]
    if (len(rows) != CONCURRENCY or len({r["request_id"] for r in rows}) != CONCURRENCY
            or any(r["input_tokens"] != INPUT_TOKENS for r in rows)):
        raise ValueError("The sample is not the frozen 128K wave")
    directory.mkdir(exist_ok=False)
    (directory / "armed").touch(exist_ok=False)
    barrier = Barrier(CONCURRENCY)
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        responses = list(pool.map(lambda row: request_one(row, barrier, url), rows))
    traces = []
    for phase in ("prefill", "decode"):
        p = directory / f"rank0-{phase}"
        receipt = json.loads((p / "window.json").read_bytes())
        artifacts = sorted(f for f in p.rglob("*") if f.is_file() and f.name != "window.json")
        if receipt["phase"] != phase or not artifacts:
            raise RuntimeError(f"Missing device trace for {phase}")
        traces.append({"window": receipt, "artifact_count": len(artifacts),
                       "artifact_bytes": sum(f.stat().st_size for f in artifacts)})
    with dataset.open("rb") as stream:
        fingerprint = sha256()
        for line in islice(stream, CONCURRENCY):
            fingerprint.update(line)
    print(json.dumps({"diagnostic_only": True, "requests": len(responses),
                      "first_wave_sha256": fingerprint.hexdigest(), "windows": traces}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
