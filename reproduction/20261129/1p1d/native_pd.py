"""Start one role of the vLLM 0.32.0 / Ascend A3 1P1D baseline."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


MODEL = "Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8"
LAYOUT = {"prefill": {"dp_size": 4, "tp_size": 4}, "decode": {"dp_size": 8, "tp_size": 2}}


def rank_command(role, ip, rank, profile, layouts):
    is_prefill = role == "prefill"
    layout = layouts[role]
    kv = {
        "kv_connector": "MooncakeHybridConnector",
        "kv_role": "kv_producer" if is_prefill else "kv_consumer",
        "kv_port": "30200",
        "kv_connector_extra_config": layouts,
    }
    extra = {
        "enable_cpu_binding": True,
        "enable_shared_expert_dp": True,
        "multistream_dsv4_dsa_overlap": True,
        "multistream_engram_overlap": True,
        "enable_flashcomm1": profile == "flashcomm1",
    }
    if is_prefill:
        extra["enable_fused_mc2"] = 1
    else:
        extra.update(
            ascend_compilation_config={"enable_npugraph_ex": True, "enable_static_kernel": False},
            recompute_scheduler_enable=True,
        )

    cmd = [
        "vllm", "serve", "/model", "--host", ip, "--port", str(19100 + rank),
        "--data-parallel-address", ip, "--data-parallel-rpc-port", "19280",
        "--data-parallel-size", str(layout["dp_size"]), "--data-parallel-rank", str(rank),
        "--tensor-parallel-size", str(layout["tp_size"]), "--enable-expert-parallel",
        "--language-model-only", "--served-model-name", MODEL, "--trust-remote-code",
        "--tokenizer-mode", "deepseek_v41", "--quantization", "ascend",
        "--safetensors-load-strategy", "lazy", "--kv-cache-dtype", "bfloat16",
        "--max-model-len", "270336", "--block-size", "128", "--gpu-memory-utilization", "0.93",
        "--max-num-batched-tokens", "8192" if is_prefill else "512",
        "--max-num-seqs", str(16 // layout["dp_size"]), "--enable-chunked-prefill",
        "--engram-config", json.dumps({"cpu_offload": True, "dp_shared_memory": True}),
        "--speculative-config", json.dumps({"method": "dspark", "num_speculative_tokens": 5}),
        "--kv-transfer-config", json.dumps(kv), "--additional-config", json.dumps(extra),
    ]
    if is_prefill:
        cmd += ["--enforce-eager", "--enable-prefix-caching"]
        cmd += ["--swa-bounded-replay" if profile == "swa" else "--no-swa-bounded-replay"]
    else:
        cmd += ["--no-enable-prefix-caching", "--no-swa-bounded-replay", "--async-scheduling"]
        cmd += ["--compilation-config", json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"})]
    return cmd


def role_commands(role, ip, nic, profile, decode_dp_size=8, prefill_hccl_buffsize=1024):
    layouts = dict(LAYOUT, decode={"dp_size": decode_dp_size, "tp_size": 16 // decode_dp_size})
    layout = layouts[role]
    commands = []
    for rank in range(layout["dp_size"]):
        start = rank * layout["tp_size"]
        devices = range(start, start + layout["tp_size"])
        env = {
            "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, devices)),
            "HCCL_IF_IP": ip,
            "HCCL_SOCKET_IFNAME": nic,
            "GLOO_SOCKET_IFNAME": nic,
            "TP_SOCKET_IFNAME": nic,
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
            "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
            "HCCL_OP_EXPANSION_MODE": "AIV",
            "HCCL_BUFFSIZE": str(prefill_hccl_buffsize) if role == "prefill" else "1024",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "OMP_NUM_THREADS": "10",
            "OMP_PROC_BIND": "false",
        }
        if role == "prefill":
            env["VLLM_SERVER_DEV_MODE"] = "1"
        commands.append({"rank": rank, "env": env, "argv": rank_command(role, ip, rank, profile, layouts)})
    return commands


def stop(_signum, _frame):
    raise InterruptedError("role shutdown requested")


def run(commands, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "argv.json").write_text(json.dumps(commands, indent=2) + "\n")
    processes = []
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for item in commands:
            with (output / f"rank-{item['rank']}.log").open("x") as log:
                proc = subprocess.Popen(item["argv"], env=dict(os.environ, **item["env"]), stdout=log, stderr=log)
            processes.append((item["rank"], proc))
        while True:
            for rank, proc in processes:
                rc = proc.poll()
                if rc is not None:
                    raise RuntimeError(f"vLLM DP rank {rank} exited with status {rc}")
            time.sleep(2)
    finally:
        for _, proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for _, proc in processes:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=LAYOUT, required=True)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--nic", required=True)
    parser.add_argument("--profile", choices=("flashcomm1", "swa"), default="flashcomm1")
    parser.add_argument("--decode-dp-size", type=int, choices=(4, 8), default=8)
    parser.add_argument("--prefill-hccl-buffsize", type=int, default=1024)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    commands = role_commands(args.role, args.ip, args.nic, args.profile, args.decode_dp_size, args.prefill_hccl_buffsize)
    if args.out is None:
        print(json.dumps(commands, indent=2))
    else:
        run(commands, args.out)


if __name__ == "__main__":
    main()
