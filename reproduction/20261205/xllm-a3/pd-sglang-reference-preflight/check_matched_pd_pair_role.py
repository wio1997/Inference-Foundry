"""Render the matching vLLM plan and check the existing two lock namespaces."""

import argparse
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys


VLLM_IMAGE = "sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c"


def lock_entries(pool, legacy):
    entries = set()
    for root, filename in ((pool, "{}"), (legacy, "device-{}.lock")):
        for device in range(16):
            st = (root / filename.format(device)).stat()
            assert stat.S_ISREG(st.st_mode)
            entries.add((st.st_dev, st.st_ino))
    assert len(entries) == 32, "The original runner needs independent locks in both namespaces"
    return [16, 16]


def render_matched_native(stage, role, pool, legacy):
    assert (stage / "preflight.exit").read_text().strip() == "0"
    role_root = stage.parent
    sglang = json.loads((stage / "sglang-role-argv.json").read_bytes())
    env = dict(value.split("=", 1) for position, value in enumerate(sglang)
               if position and sglang[position-1] == "-e" and "=" in value)
    nic = env["HCCL_SOCKET_IFNAME"]
    route = (stage / "peer-route.txt").read_text().split()
    assert route[route.index("dev") + 1] == nic
    locks = lock_entries(pool, legacy)
    image = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}} {{.Architecture}}", VLLM_IMAGE],
                                    text=True, timeout=20).strip()
    assert image == f"{VLLM_IMAGE} arm64"
    source = role_root / "recipe/reproduction/20261129/1p1d/native_pd.py"
    raw = subprocess.check_output([sys.executable, str(source), "--role", role, "--ip", env["HCCL_IF_IP"],
                                   "--nic", nic, "--decode-dp-size", "4", "--prefill-hccl-buffsize", "512"], timeout=25)
    programs = json.loads(raw)
    assert len(programs) == 4 and {p["rank"] for p in programs} == set(range(4))
    actual_devices = set()
    is_prefill = role == "prefill"
    for program in programs:
        opts = program["argv"]
        assert opts[:3] == ["vllm", "serve", "/model"]
        for key, value in {"--tensor-parallel-size": "4", "--data-parallel-size": "4", "--max-num-seqs": "4",
                           "--max-num-batched-tokens": "8192" if is_prefill else "512",
                           "--max-model-len": "270336", "--block-size": "128", "--kv-cache-dtype": "bfloat16"}.items():
            assert opts.count(key) == 1 and opts[opts.index(key) + 1] == value, key
        assert ("--enforce-eager" in opts) == is_prefill
        if not is_prefill:
            compile_config = json.loads(opts[opts.index("--compilation-config") + 1])
            assert compile_config["cudagraph_mode"] == "FULL_DECODE_ONLY"
        spec = json.loads(opts[opts.index("--speculative-config") + 1])
        assert spec == {"method": "dspark", "num_speculative_tokens": 5}
        kv = json.loads(opts[opts.index("--kv-transfer-config") + 1])
        assert kv["kv_connector"] == "MooncakeHybridConnector"
        assert kv["kv_role"] == ("kv_producer" if is_prefill else "kv_consumer")
        assert kv["kv_connector_extra_config"]["decode"] == {"dp_size": 4, "tp_size": 4}
        runtime = program["env"]
        devices = set(map(int, runtime["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
        assert len(devices) == 4 and not (actual_devices & devices)
        actual_devices.update(devices)
        assert runtime["HCCL_BUFFSIZE"] == ("512" if is_prefill else "1024")
    assert actual_devices == set(range(16))
    out = stage / "vllm-matched-role-argv.json"
    out.write_bytes(raw)
    print(json.dumps({"role": role, "image": VLLM_IMAGE, "argv_sha256": hashlib.sha256(raw).hexdigest(),
                      "dp": 4, "tp": 4, "logical_devices": 16, "lock_files_checked_per_namespace": locks,
                      "peer_route_matches_pinned_nic": True, "locks_acquired": False, "service_started": False}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("role", choices=("prefill", "decode"))
    p.add_argument("pool", type=Path)
    p.add_argument("legacy", type=Path)
    args = p.parse_args()
    render_matched_native(args.stage.resolve(strict=True), args.role, args.pool, args.legacy)


if __name__ == "__main__":
    main()
