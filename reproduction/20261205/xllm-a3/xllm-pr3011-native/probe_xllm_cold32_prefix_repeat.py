"""Exercise the same prompt prefixes twice at C1 and twice at C16."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener


def source_prompts(run):
    bench = run / "aisbench"
    proof_path = bench / "formal_32768_validated.json"
    proof = json.loads(proof_path.read_bytes())
    request = proof["request"]
    if not request["exact_actual_inputs_match_shared_dataset"] or not proof["steady_activity_passed"]:
        raise ValueError("Expected the qualified frozen 32K inputs")
    raw = (bench / request["details"]).read_bytes()
    if sha256(raw).hexdigest() != request["details_sha256"]:
        raise ValueError("Frozen details changed")
    records = [json.loads(line) for line in raw.splitlines()]
    prompts = {sha256(record["input"].encode()).hexdigest(): record["input"] for record in records
               if record["success"] and record["input_tokens"] == 32768}
    if len(records) != 32 or len(prompts) != 32:
        raise ValueError("Expected 32 distinct qualified prompts")
    return prompts, sha256(proof_path.read_bytes()).hexdigest()


def request_prefix(url, model, prompt, request_id):
    body = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": 16, "min_tokens": 16,
        "temperature": 0, "ignore_eos": True, "stream": True,
    }).encode()
    request = Request(url, body, {"Content-Type": "application/json", "x-request-id": request_id})
    opener = build_opener(ProxyHandler({}))
    parts = []
    reasons = []
    with opener.open(request, timeout=240) as response:
        if response.headers.get("x-request-id") != request_id:
            raise ValueError("The server did not return the diagnostic request ID")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            packet = json.loads(data)
            if "error" in packet:
                raise ValueError("Model streaming returned an error")
            for choice in packet.get("choices", []):
                parts.append(choice.get("text", ""))
                if choice.get("finish_reason"):
                    reasons.append(choice["finish_reason"])
    if reasons != ["length"] or not any(parts):
        raise ValueError("Expected a complete 16-token prefix")
    return "".join(parts)


def wave(url, model, prompts, keys, concurrency, stage, wave_number, request_fn=request_prefix):
    def run(item):
        index, key = item
        request_id = f"task18-prefix-{stage}-c{concurrency}-r{wave_number}-i{index:02}"
        return key, request_id, request_fn(url, model, prompts[key], request_id)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return {key: (request_id, output) for key, request_id, output in pool.map(run, enumerate(keys))}


def summarize(outputs):
    paired = {}
    for key, (first_id, first_output) in outputs[0].items():
        second_id, second_output = outputs[1][key]
        paired[key] = {
            "exact": first_output == second_output,
            "request_ids": [first_id, second_id],
            "output_sha256": [sha256(text.encode()).hexdigest() for text in (first_output, second_output)],
        }
    return paired


def verify_completions(log, request_ids, output_tokens=16):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        results = {}
        for record in log.read_text(errors="replace").splitlines():
            if "request.cpp:" not in record or "x-request-id: task18-prefix-" not in record:
                continue
            fields = dict(field.partition(": ")[::2] for field in record.split("] ", 1)[1].split(", "))
            identity = fields.get("x-request-id")
            if identity not in request_ids:
                continue
            if identity in results or (fields.get("prompt_tokens"), fields.get("generated_tokens"),
                                       fields.get("num_prefix_cache_tokens"), fields.get("temperature")) != (
                                           "32768", str(output_tokens), "0", "0"):
                raise ValueError("Unexpected short-prefix completion contract")
            if output_tokens == 1:
                results[identity] = int(fields.get("speculative_verified_rounds", "0"))
            else:
                results[identity] = int(fields["speculative_verified_rounds"])
        if results.keys() == request_ids:
            return results
        time.sleep(.25)
    raise ValueError("Expected server completion records for all diagnostic requests")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frozen_source_run", type=Path)
    cli.add_argument("service_run", type=Path)
    args = cli.parse_args()
    prompts, source_sha = source_prompts(args.frozen_source_run)
    model, = json.loads((args.service_run / "models.json").read_bytes())["data"]
    keys = sorted(prompts)[:16]
    stage = args.service_run.name.rsplit(".", 1)[-1]
    url = "http://127.0.0.1:18518/v1/completions"
    c1 = [wave(url, model["id"], prompts, keys[:4], 1, stage, i) for i in range(2)]
    c16 = [wave(url, model["id"], prompts, keys, 16, stage, i) for i in range(2)]
    ids = {identity for group in (c1, c16) for trial in group for identity, _ in trial.values()}
    result = {
        "scope": "Frozen cold 32K payloads, temperature zero, 16 output tokens, streaming API. Diagnostic only.",
        "source_formal_receipt_sha256": source_sha,
        "c1": summarize(c1),
        "c16": summarize(c16),
        "c1_vs_c16_first_wave": {key: c1[0][key][1] == c16[0][key][1] for key in keys[:4]},
    }
    (args.service_run / "prefix-diagnostic-before-server-gates.json").write_text(json.dumps(result, indent=2))
    result["server_verified_rounds"] = verify_completions(args.service_run / "rank-0.log", ids)
    print(json.dumps(result, indent=2))
