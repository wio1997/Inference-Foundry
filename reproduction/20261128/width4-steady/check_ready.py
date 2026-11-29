"""Read the effective service configuration and verify one real completion."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

HOME = Path(__file__).resolve().parent


def expect(actual, expected):
    for k, value in expected.items():
        observed = actual[k]
        if isinstance(value, dict):
            expect(observed, value)
        else:
            assert observed == value, (k, value, observed)


def check_native(actual):
    expect(actual, {
        "model_config": {"max_model_len": 270336, "dtype": "torch.bfloat16", "quantization": "ascend"},
        "scheduler_config": {"max_num_batched_tokens": 8192, "max_num_seqs": 4,
                             "enable_chunked_prefill": True, "async_scheduling": True},
        "parallel_config": {"data_parallel_size": 4, "tensor_parallel_size": 4, "enable_expert_parallel": True,
                            "all2all_backend": "allgather_reducescatter"},
        "cache_config": {"block_size": 128, "cache_dtype": "bfloat16", "enable_prefix_caching": True,
                         "swa_bounded_replay": False, "gpu_memory_utilization": 0.93},
        "engram_config": {"cpu_offload": True, "dp_shared_memory": True},
        "speculative_config": {"method": "dspark", "num_speculative_tokens": 5, "enforce_eager": False},
        "additional_config": json.loads((HOME / "deployment/vllm-extra-expected.json").read_text()),
    })
    assert actual["compilation_config"]["cudagraph_mode"] in ("FULL_DECODE_ONLY", [2, 0])


def check_sglang(actual):
    expect(actual, {"tp_size": 16, "ep_size": 16, "attn_dp_size": 4, "chunked_prefill_size": 8192,
                    "max_running_requests": 16, "speculative_dspark_block_size": 4,
                    "speculative_num_draft_tokens": 5, "kv_cache_dtype": "bfloat16", "speculative_algorithm": "DSPARK",
                    "engram_config": {"placement": "cpu", "replication": "per_node", "lookup": "all_reduce"}})


def read(port, path, payload=None, timeout=20):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                     data=json.dumps(payload).encode() if payload is not None else None,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        assert response.status == 200
        return response.read()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=("sglang", "vllm"), required=True)
    p.add_argument("--container", required=True)
    args = p.parse_args()
    expected = json.loads((HOME / f"deployment/{args.engine}-docker.json").read_text())
    image = expected[expected.index("--entrypoint") + 2]
    container = json.loads(subprocess.check_output(["docker", "inspect", args.container], text=True, timeout=25))[0]
    host = Path("/proc") / str(container["State"]["Pid"])
    assert container["Image"] == image and container["State"]["Running"]
    assert container["Id"] in (host / "cgroup").read_text()
    assert (host / "stat").read_text().split(") ", 1)[1][0] != "Z"
    assert (host / "cmdline").read_bytes().strip(bytes([0]))
    port = 18168 if args.engine == "vllm" else 18167
    path = "/server_info?config_format=json" if args.engine == "vllm" else "/server_info"
    config = json.loads(read(port, path))
    if args.engine == "vllm":
        check_native(config["vllm_config"])
    else:
        check_sglang(config)
    read(port, "/health")
    models = json.loads(read(port, "/v1/models"))["data"]
    assert len(models) == 1 and models[0]["id"]
    shared = {"model": models[0]["id"], "max_tokens": 1, "temperature": 0, "ignore_eos": True}
    probes = (
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "1+1="}]}),
        ("/v1/completions", {"prompt": "1+1="}),
    )
    for path, query in probes:
        start = time.monotonic()
        try:
            answer = json.loads(read(port, path, {**shared, **query}, timeout=120))
        except urllib.error.HTTPError as exc:
            if path == probes[0][0] and exc.code in (400, 404, 422):
                continue
            raise
        elapsed = time.monotonic() - start
        if answer.get("usage", {}).get("completion_tokens", 0) >= 1 and answer.get("choices") and elapsed > .005:
            print(json.dumps({"engine": args.engine, "model": models[0]["id"], "endpoint": path,
                              "image": image, "completion_tokens": answer["usage"]["completion_tokens"],
                              "elapsed_s": elapsed}))
            return
    raise RuntimeError("The running service produced no completion token")


if __name__ == "__main__":
    main()
