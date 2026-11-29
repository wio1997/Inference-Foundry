"""Render a role-specific Docker argv from the pinned 910C SGLang recipe."""

import argparse
import json
from pathlib import Path
import shlex


def render(recipe, runtime, model, role, ip, prefill_ip, attempt, transfer_protocol, backend, nic, mooncake_patch=None, a3_pd_pool_patch=None, plain_static_memory=False, decode_padded_heads=False, disable_expandable_segments=False, fuseep_dp8_patch=None, mooncake_segment_patch=None, decode_mhc_patch=None, decode_max_total_tokens=None, decode_dp_size=8, prefill_fuseep_patch=None, prefill_hccl_buffsize=None, prefill_load_balance=None, prefill_bootstrap_port=19410):
    observed = recipe / "deployment" / "sglang-docker.json"
    argv = json.loads(observed.read_text())
    for i, token in enumerate(argv):
        previous = argv[i - 1] if i else None
        if previous == "-v":
            argv[i] = token.replace("<TASK_ROOT>", str(runtime), 1).replace("<MODEL_ROOT>", str(model), 1)
        elif previous == "--name":
            argv[i] = f"foundry-pd-{attempt}-{role}"

    is_prefill = role == "prefill"
    fuseep_patch = prefill_fuseep_patch if is_prefill else fuseep_dp8_patch
    if fuseep_patch:
        destination = ":/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py:ro"
        mounts = [i for i, token in enumerate(argv) if i and argv[i - 1] == "-v" and token.endswith(destination)]
        assert len(mounts) == 1, mounts
        argv[mounts[0]] = f"{fuseep_patch.resolve(strict=True)}{destination}"
    script = argv[-1]
    script = script.replace("--host 127.0.0.1 --port 18167", f"--host {ip} --port 19400", 1)
    if not is_prefill:
        script = script.replace("--dp-size 4", f"--dp-size {decode_dp_size}", 1)
        if decode_max_total_tokens is not None:
            assert decode_max_total_tokens >= (16 // decode_dp_size) * 270336
            assert script.count("--max-total-tokens 1100000") == 1
            script = script.replace("--max-total-tokens 1100000", f"--max-total-tokens {decode_max_total_tokens}", 1)
    script += f" --disaggregation-mode {role} --disaggregation-transfer-backend {backend}"
    script += f" --disaggregation-bootstrap-port {prefill_bootstrap_port if is_prefill else 19410}"
    if is_prefill and prefill_load_balance:
        script += f" --load-balance-method {prefill_load_balance}"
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
    if is_prefill and prefill_hccl_buffsize is not None:
        assert prefill_hccl_buffsize > 0
        environment["HCCL_BUFFSIZE"] = str(prefill_hccl_buffsize)
    if plain_static_memory:
        environment["ZBAL_NPU_ALLOC_CONF"] = "use_vmm_for_static_memory:False"
    if disable_expandable_segments:
        environment["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:False"
    if decode_padded_heads and not is_prefill:
        environment["SGLANG_V41_A3_EXACT_HEADS"] = "0"
    if mooncake_segment_patch:
        entry = argv.index("--entrypoint")
        destination = "/sgl-workspace/sglang/python/sglang/srt/disaggregation/mooncake/conn.py"
        argv[entry:entry] = ["-v", f"{mooncake_segment_patch.resolve(strict=True)}:{destination}:ro"]
        environment["SGLANG_A3_PD_REGISTER_TORCH_SEGMENTS"] = "1"
    if decode_mhc_patch and not is_prefill:
        destination = ":/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:ro"
        mounts = [i for i, token in enumerate(argv) if i and argv[i - 1] == "-v" and token.endswith(destination)]
        assert len(mounts) == 1, mounts
        argv[mounts[0]] = f"{decode_mhc_patch.resolve(strict=True)}{destination}"
        environment["SGLANG_A3_PD_DECODE_SMALL_MHC_FALLBACK"] = "1"
    if a3_pd_pool_patch:
        entry = argv.index("--entrypoint")
        source = a3_pd_pool_patch.resolve(strict=True)
        argv[entry:entry] = ["-v", f"{source}:/task/compat/runtime/g31/a3_v41_pool_candidate.py:ro"]
        if not is_prefill and decode_dp_size == 8:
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
    parser.add_argument("--plain-static-memory", action="store_true")
    parser.add_argument("--decode-padded-heads", action="store_true")
    parser.add_argument("--disable-expandable-segments", action="store_true")
    parser.add_argument("--fuseep-dp8-patch", type=Path)
    parser.add_argument("--prefill-fuseep-patch", type=Path)
    parser.add_argument("--prefill-hccl-buffsize", type=int)
    parser.add_argument("--prefill-load-balance", choices=("round_robin", "follow_bootstrap_room"))
    parser.add_argument("--prefill-bootstrap-port", type=int, default=19410)
    parser.add_argument("--mooncake-segment-patch", type=Path)
    parser.add_argument("--decode-mhc-patch", type=Path)
    parser.add_argument("--decode-max-total-tokens", type=int)
    parser.add_argument("--decode-dp-size", type=int, choices=(4, 8), default=8)
    parser.add_argument("--transfer-protocol", choices=("device_rdma", "sdma"), default="device_rdma")
    parser.add_argument("--shell", action="store_true")
    args = parser.parse_args()
    argv = render(args.recipe, args.runtime, args.model, args.role, args.ip, args.prefill_ip, args.attempt, args.transfer_protocol, args.backend, args.nic, args.mooncake_patch, args.a3_pd_pool_patch, args.plain_static_memory, args.decode_padded_heads, args.disable_expandable_segments, args.fuseep_dp8_patch, args.mooncake_segment_patch, args.decode_mhc_patch, args.decode_max_total_tokens, args.decode_dp_size, args.prefill_fuseep_patch, args.prefill_hccl_buffsize, args.prefill_load_balance, args.prefill_bootstrap_port)
    print(shlex.join(argv) if args.shell else json.dumps(argv, indent=2))


if __name__ == "__main__":
    main()
