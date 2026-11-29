"""Use the archived AISBench workload through an already verified 1P1D proxy."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import time
import urllib.request


CLIENT = "sha256:05358d58d23f2679c71e48d93797d5d2a28d72eedc7fb4900479c89955465d76"
PROFILES = (32768, 65536, 131072, 262144)
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def digest(path):
    with path.open("rb") as f:
        state = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            state.update(block)
    return state.hexdigest()


def recipe_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def request(url, data=None, method=None, timeout=90):
    headers = {"Content-Type": "application/json"} if data is not None else {}
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with HTTP.open(req, timeout=timeout) as response:
        return response.read()


def canary(proxy, output):
    model = json.loads(request(f"{proxy}/v1/models"))["data"][0]["id"]
    data = {"model": model, "prompt": "Paris is the capital of", "temperature": 0, "max_tokens": 8}
    started = time.monotonic()
    raw = request(f"{proxy}/v1/completions", data, timeout=180)
    elapsed = time.monotonic() - started
    result = json.loads(raw)
    output.write_bytes(raw)
    assert elapsed >= 0.005
    assert result["usage"]["completion_tokens"] >= 1
    assert result.get("choices")
    print(json.dumps({"served_model": model, "completion_tokens": result["usage"]["completion_tokens"], "elapsed_s": elapsed}), flush=True)


def reset_prefix_cache(engine, endpoints, output):
    receipts = []
    path = "/reset_prefix_cache" if engine == "vllm" else "/flush_cache?timeout=60"
    for base in endpoints:
        raw = request(base.rstrip("/") + path, method="POST")
        if engine == "vllm":
            assert raw.strip().lower() != b"false", base
        else:
            assert b"Cache flushed" in raw, (base, raw[:160])
        receipts.append({"endpoint": base, "receipt": raw.decode(errors="replace")})
    output.write_text(json.dumps(receipts, indent=2) + "\n")


def add_boundary(out, phase, length, stage):
    with (out / "phase_boundaries.jsonl").open("a") as f:
        f.write(json.dumps({"stage": stage, "input_tokens": length, "phase": phase, "wall_epoch_seconds": time.time()}) + "\n")


def wait_marker(path):
    deadline = time.monotonic() + 300
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"role evidence marker is missing: {path}")
        time.sleep(1)


def launch(args):
    runtime = args.runtime.resolve()
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + args.engine
    out = runtime / "pd-results" / run
    out.mkdir(parents=True, exist_ok=False)
    configs = out / "configs"
    configs.mkdir()
    (runtime / "client-tmp").mkdir(exist_ok=True)
    (out / "clock_anchor.json").write_text(json.dumps({"wall_epoch_seconds": time.time(), "monotonic_seconds": time.monotonic()}))
    manifest = json.loads((runtime / "datasets/manifest.json").read_text())
    for profile in manifest["profiles"]:
        path = runtime / profile["path"].removeprefix("/task/")
        assert digest(path) == profile["sha256"], path
    controls = json.loads((runtime / "configs/weight_control_hashes.json").read_text())
    for rel, item in controls.items():
        assert digest(args.model / rel) == item["expected"], rel
    validate = recipe_module(runtime / "validate_requests.py").validate_request_phase
    timestamps = recipe_module(runtime / "verify_timestamps.py").verify_phase
    analyze = recipe_module(runtime / "analyze_aisbench_results.py").analyze

    client = f"foundry-pd-bench-{run.lower()}"
    container = [
        "docker", "run", "-d", "--rm", "--name", client, "--label", "repro.scope=foundry-1p1d",
        "--network", "host", "--runtime", "runc", "--cpus", "8", "--memory", "32g",
        "-v", f"{runtime}:/task", "-v", f"{args.model.resolve()}:/task/tokenizer:ro",
        "-e", "TMPDIR=/task/client-tmp", "--entrypoint", "sleep", CLIENT, "10800",
    ]
    subprocess.run(container, check=True, capture_output=True, timeout=60)
    try:
        canary(f"http://127.0.0.1:{args.proxy_port}", out / "canary.json")
        for length in args.profiles:
            for phase, count in (("warmup", 16), ("formal", 32)):
                gate = None
                if phase == "formal" and args.formal_gate_dir:
                    gate = args.formal_gate_dir / f"formal_{length}"
                    gate.mkdir(parents=True, exist_ok=False)
                    (gate / "result_path").write_text(str(out) + "\n")
                    wait_marker(gate / "start")
                original = runtime / "configs" / f"aisbench_{args.engine}_{phase}_{length}.py"
                host_port = "host_port=18168" if args.engine == "vllm" else "host_port=18167"
                body = original.read_text()
                assert body.count(host_port) == 1, original
                conf = configs / original.name
                conf.write_text(body.replace(host_port, f"host_port={args.proxy_port}", 1))
                reset_prefix_cache(args.engine, args.reset_endpoint, out / f"{phase}_{length}_reset.json")
                cmd = [
                    "docker", "exec", client, "timeout", "--signal=TERM", "--kill-after=30", "1500", "ais_bench",
                    f"/task/{conf.relative_to(runtime)}", "--mode", "perf", "--num-warmups", "0",
                    "--num-prompts", str(count), "--max-num-workers", "1",
                    "--work-dir", f"/task/{out.relative_to(runtime)}/{phase}_{length}",
                ]
                (out / f"{phase}_{length}_command.json").write_text(json.dumps(cmd) + "\n")
                add_boundary(out, phase, length, "before_CLI")
                with (out / f"{phase}_{length}_cli.log").open("x") as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1550)
                add_boundary(out, phase, length, "after_CLI")
                details = list((out / f"{phase}_{length}").rglob("*_details.jsonl"))
                assert len(details) == 1, details
                result = validate(runtime, out, details[0], phase, length, count)
                result["SQLite_timestamp_contract"] = timestamps(runtime, out, details[0], phase, length)
                if phase == "formal":
                    result["official_metrics"] = analyze(out, length)
                result["scope"] = "请求、token 和客户端时钟已校验，稳态与两节点设备归属须结合服务端证据。"
                (out / f"{phase}_{length}_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
                print(json.dumps({"path": str(out), "phase": phase, "length": length, "success": count, "output_tps": result["output_tokens_per_s"]}), flush=True)
                if gate and args.hold_after_formal:
                    (gate / "done").touch()
                    wait_marker(gate / "continue")
    finally:
        subprocess.run(["docker", "stop", "--time", "15", client], check=False, timeout=40)


def stop(_signum, _frame):
    raise InterruptedError("benchmark stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", choices=("vllm", "sglang"), required=True)
    parser.add_argument("--proxy-port", type=int, required=True)
    parser.add_argument("--reset-endpoint", action="append", required=True)
    parser.add_argument("--profiles", type=int, nargs="+", choices=PROFILES, default=PROFILES)
    parser.add_argument("--benchmark-lock", type=Path)
    parser.add_argument("--formal-gate-dir", type=Path, help="Wait for a formal_N/start marker after warmup")
    parser.add_argument("--hold-after-formal", action="store_true", help="Wait for formal_N/continue after writing results")
    args = parser.parse_args()
    assert len(set(args.profiles)) == len(args.profiles)
    assert not args.hold_after_formal or args.formal_gate_dir
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with args.benchmark_lock.open("a") if args.benchmark_lock else nullcontext() as lock:
        if lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args)


if __name__ == "__main__":
    main()
