"""Render a role-specific Docker argv from the pinned 910C SGLang recipe."""

import argparse
import json
from pathlib import Path
import shlex


def render(recipe, runtime, model, role, ip, prefill_ip, attempt, transfer_protocol, backend, nic, mooncake_patch=None, a3_pd_pool_patch=None):
    observed = recipe / "deployment" / "sglang-docker.json"
    argv = json.loads(observed.read_text())
    for i, token in enumerate(argv):
        previous = argv[i - 1] if i else None
        if previous == "-v":
            argv[i] = token.replace("<TASK_ROOT>", str(runtime), 1).replace("<MODEL_ROOT>", str(model), 1)
        elif previous == "--name":
            argv[i] = f"foundry-pd-{attempt}-{role}"

    is_prefill = role == "prefill"
    script = argv[-1]
    script = script.replace("--host 127.0.0.1 --port 18167", f"--host {ip} --port 19400", 1)
    if not is_prefill:
        script = script.replace("--dp-size 4", "--dp-size 8", 1)
    script += f" --disaggregation-mode {role} --disaggregation-transfer-backend {backend}"
    script += " --disaggregation-bootstrap-port 19410"
    if backend == "mooncake":
        script = script.replace(
            "; exec python3 -m sglang.launch_server",
            "; export LD_LIBRARY_PATH=/task/mooncake-dependency/lib:$LD_LIBRARY_PATH; exec python3 -m sglang.launch_server",
            1,
        )
    argv[-1] = script

    environment = {
        "SGLANG_HOST_IP": ip,
        "HCCL_IF_IP": ip,
        "HCCL_SOCKET_IFNAME": nic,
        "GLOO_SOCKET_IFNAME": nic,
        "SGLANG_BALANCED_REFILL_ROUTE": "1" if is_prefill else "0",
        "SGLANG_QLI_LOCAL_PREPARATION": "1" if is_prefill else "0",
    }
    if a3_pd_pool_patch:
        entry = argv.index("--entrypoint")
        source = a3_pd_pool_patch.resolve(strict=True)
        argv[entry:entry] = ["-v", f"{source}:/task/compat/runtime/g31/a3_v41_pool_candidate.py:ro"]
        if not is_prefill:
            environment["SGLANG_NPU_MHC_ROW_SHARD"] = "0"
    if backend == "ascend":
        environment["ASCEND_MF_STORE_URL"] = f"tcp://{prefill_ip}:19412"
        environment["ASCEND_MF_TRANSFER_PROTOCOL"] = transfer_protocol
    else:
        environment["ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE"] = "1"
        environment["SGLANG_RAGGED_VERIFY_MODE"] = "static"
        if mooncake_patch:
            environment["ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE"] = "0"
            environment["MOONCAKE_PROTOCOL"] = "ascend"
            code = "/sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py"
            entry = argv.index("--entrypoint")
            argv[entry:entry] = ["-v", f"{mooncake_patch.resolve(strict=True)}:{code}:ro"]
        for i, token in enumerate(argv):
            if i and argv[i - 1] == "-e" and token.startswith("PYTHONPATH="):
                argv[i] = token.replace("PYTHONPATH=", "PYTHONPATH=/task/mooncake-dependency:", 1)
                break
    for key, value in environment.items():
        for i, token in enumerate(argv):
            if i and argv[i - 1] == "-e" and token.startswith(f"{key}="):
                argv[i] = f"{key}={value}"
                break
        else:
            entry = argv.index("--entrypoint")
            argv[entry:entry] = ["-e", f"{key}={value}"]
    entry = argv.index("--entrypoint")
    argv[entry:entry] = ["--label", "repro.scope=foundry-1p1d", "--label", f"repro.attempt={attempt}"]
    return argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--role", choices=("prefill", "decode"), required=True)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--prefill-ip", required=True)
    parser.add_argument("--nic", required=True)
    parser.add_argument("--attempt", default="sglang1")
    parser.add_argument("--backend", choices=("ascend", "mooncake"), default="mooncake")
    parser.add_argument("--mooncake-patch", type=Path)
    parser.add_argument("--a3-pd-pool-patch", type=Path)
    parser.add_argument("--transfer-protocol", choices=("device_rdma", "sdma"), default="device_rdma")
    parser.add_argument("--shell", action="store_true")
    args = parser.parse_args()
    argv = render(args.recipe, args.runtime, args.model, args.role, args.ip, args.prefill_ip, args.attempt, args.transfer_protocol, args.backend, args.nic, args.mooncake_patch, args.a3_pd_pool_patch)
    print(shlex.join(argv) if args.shell else json.dumps(argv, indent=2))


if __name__ == "__main__":
    main()
