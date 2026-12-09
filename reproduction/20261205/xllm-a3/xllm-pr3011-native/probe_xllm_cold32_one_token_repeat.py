"""Locate cold output divergence relative to the first returned token."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from probe_xllm_cold32_prefix_repeat import source_prompts, summarize, verify_completions, wave


def request_one_token(url, model, prompt, request_id):
    body = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": 1, "min_tokens": 1,
        "temperature": 0, "ignore_eos": True, "stream": False, "logprobs": 2,
    }).encode()
    request = Request(url, body, {"Content-Type": "application/json", "x-request-id": request_id})
    opener = build_opener(ProxyHandler({}))
    with opener.open(request, timeout=240) as response:
        if response.headers.get("x-request-id") != request_id:
            raise ValueError("The server did not return the diagnostic request ID")
        data = json.load(response)
    choice, = data["choices"]
    usage = data["usage"]
    if (choice["finish_reason"], usage["prompt_tokens"], usage["completion_tokens"]) != ("length", 32768, 1):
        raise ValueError("Expected one output token on the complete 32K prompt")
    probabilities = choice["logprobs"]
    token, = probabilities["tokens"]
    alternatives, = probabilities["top_logprobs"]
    scores = sorted(alternatives.values(), reverse=True)
    return {
        "decoded_token": token,
        "reported_top_two_logprob_gap": scores[0] - scores[1] if len(scores) >= 2 else None,
    }


def compare_trials(trials):
    tokens = [{key: (identity, obs["decoded_token"]) for key, (identity, obs) in trial.items()}
              for trial in trials]
    return summarize(tokens)


def collect(source_sha, c1, c16, service_run):
    observations = {identity: obs for group in (c1, c16) for trial in group for identity, obs in trial.values()}
    result = {
        "scope": "Cold 32K, one output token, temperature zero, logprobs requested. Decoded token strings are not numeric token IDs.",
        "source_formal_receipt_sha256": source_sha,
        "c1": compare_trials(c1),
        "api_token_evidence": {
            identity: {
                "decoded_token_sha256": sha256(obs["decoded_token"].encode()).hexdigest(),
                "reported_top_two_logprob_gap": obs["reported_top_two_logprob_gap"],
            } for identity, obs in observations.items()
        },
    }
    if c16:
        result["c16"] = compare_trials(c16)
        result["c1_vs_c16_first_wave"] = {
            key: value[1]["decoded_token"] == c16[0][key][1]["decoded_token"]
            for key, value in c1[0].items()
        }
    (service_run / "one-token-diagnostic-before-server-gates.json").write_text(json.dumps(result, indent=2))
    counts = verify_completions(service_run / "rank-0.log", observations.keys(), output_tokens=1)
    result["server_verified_rounds"] = counts
    result["no_rounds_recorded_before_completion"] = not any(counts.values())
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frozen_source_run", type=Path)
    cli.add_argument("service_run", type=Path)
    cli.add_argument("--c1-only", action="store_true")
    args = cli.parse_args()
    prompts, source_sha = source_prompts(args.frozen_source_run)
    model, = json.loads((args.service_run / "models.json").read_bytes())["data"]
    keys = sorted(prompts)[:16]
    stage = args.service_run.name.rsplit(".", 1)[-1]
    url = "http://127.0.0.1:18518/v1/completions"
    c1 = [wave(url, model["id"], prompts, keys[:4], 1, stage, i, request_one_token) for i in range(2)]
    result = collect(source_sha, c1, [], args.service_run)
    (args.service_run / "one-token-c1-verified.json").write_text(json.dumps(result, indent=2))
    if not args.c1_only:
        c16 = [wave(url, model["id"], prompts, keys, 16, stage, i, request_one_token) for i in range(2)]
        result = collect(source_sha, c1, c16, args.service_run)
    print(json.dumps(result, indent=2))
