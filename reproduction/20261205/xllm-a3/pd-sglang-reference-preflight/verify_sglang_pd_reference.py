"""Verify the archived 1P1D assets and role argv before requesting any cards."""

import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess


SGLANG_IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
LENGTHS = (32768, 65536, 131072, 262144)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def endpoints(root, role, prefill_ip, decode_ip):
    ip, peer = ((prefill_ip, decode_ip) if role == "prefill" else (decode_ip, prefill_ip))
    assert ipaddress.IPv4Address(ip) != ipaddress.IPv4Address(peer)
    programs = read(root / "vllm-role-argv.json")
    assert programs and {p["env"]["HCCL_IF_IP"] for p in programs} == {ip}
    nic, = {p["env"]["HCCL_SOCKET_IFNAME"] for p in programs}
    assert re.fullmatch(r"[A-Za-z0-9_.:-]+", nic)
    addresses = json.loads(subprocess.check_output(["ip", "-j", "address", "show", "dev", nic]))
    assert any(address.get("local") == ip for row in addresses for address in row["addr_info"])
    print(ip, nic, peer)


def find_model(recipe, search_roots):
    controls = read(recipe / "reproduction/20261128/model-control-hashes.json")
    assert len(controls) == 6
    directories = subprocess.run(["find", *map(str, search_roots), "-maxdepth", "6", "-type", "d",
                                  "-iname", "*DeepSeek-V4.1-Flash-1017-w8a8", "-print"],
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 timeout=90).stdout.splitlines()
    for candidate in sorted(set(directories)):
        path = Path(candidate).resolve()
        if not all((path / name).is_file() and digest(path / name) == sha for name, sha in controls.items()):
            continue
        shards = set(read(path / "quant_model_weights.safetensors.index.json")["weight_map"].values())
        if len(shards) == 142 and all((path / name).is_file() for name in shards):
            print(path)
            return
    raise ValueError("No checkpoint matches the frozen controls and 142 referenced shards")


def stage_datasets(runtime, source):
    manifest = runtime / "datasets/manifest.json"
    profiles = read(manifest)["profiles"]
    assert {(p["input_tokens"], p["phase"]) for p in profiles} == {
        (length, phase) for length in LENGTHS for phase in ("warmup", "formal")
    }
    assert len(profiles) == 8
    verified = []
    for profile in profiles:
        name = f'{profile["phase"]}_input_{profile["input_tokens"]}.jsonl'
        assert profile["path"] == "/task/datasets/" + name
        source_file = (source / name).resolve(strict=True)
        assert digest(source_file) == profile["sha256"]
        dest = runtime / "datasets" / name
        try:
            os.link(source_file, dest)
        except OSError:
            shutil.copyfile(source_file, dest)
        assert digest(dest) == profile["sha256"]
        config = runtime / "configs" / f'aisbench_sglang_{profile["phase"]}_{profile["input_tokens"]}.py'
        compile(config.read_bytes(), config.name, "exec")
        verified.append({"name": name, "sha256": profile["sha256"], "config_sha256": digest(config)})
    for file in (runtime / "assets-state.json", runtime / "stage.json"):
        data = read(file)
        assert data["datasets_staged"] is False
        data["datasets_staged"] = True
        next_file = file.with_suffix(".next")
        next_file.write_text(json.dumps(data, indent=2) + "\n")
        next_file.replace(file)
    print(json.dumps({"manifest_sha256": digest(manifest), "verified": verified}, indent=2))


def rendered(stage, role, attempt):
    argv_file = stage / "sglang-role-argv.json"
    argv = read(argv_file)
    assert argv[:2] == ["docker", "run"]
    assert argv[argv.index("--entrypoint") + 2] == SGLANG_IMAGE
    assert argv[argv.index("--name") + 1] == f"foundry-pd-{attempt}-{role}"
    assert "repro.scope=foundry-1p1d" in argv and f"repro.attempt={attempt}" in argv
    mounts = [argv[i+1] for i, token in enumerate(argv) if token == "-v"]
    assert mounts and all(Path(mount.split(":", 1)[0]).exists() for mount in mounts)
    devices = {argv[i+1] for i, token in enumerate(argv) if token == "--device"}
    assert {f"/dev/davinci{i}" for i in range(16)} <= devices
    command = shlex.split(argv[-1].split("exec python3 -m sglang.launch_server", 1)[1])
    required = {"--tp-size": "16", "--dp-size": "4", "--ep-size": "16", "--max-running-requests": "16",
                "--context-length": "270336", "--page-size": "128", "--kv-cache-dtype": "bfloat16",
                "--speculative-num-draft-tokens": "5", "--disaggregation-mode": role,
                "--disaggregation-transfer-backend": "mooncake",
                "--disaggregation-bootstrap-port": "19411" if role == "prefill" else "19410"}
    if role == "prefill":
        required["--load-balance-method"] = "round_robin"
        assert "HCCL_BUFFSIZE=512" in argv
    for key, value in required.items():
        assert command.count(key) == 1 and command[command.index(key) + 1] == value, (key, value)
    assert {"SGLANG_RAGGED_VERIFY_MODE=static", "MOONCAKE_PROTOCOL=ascend",
            "SGLANG_A3_PD_REGISTER_TORCH_SEGMENTS=1"}.issubset(argv)
    pins = read(stage / "runtime/pinned-binary-verification.json")
    assert pins["matches"] == 23
    datasets_staged = read(stage / "runtime/assets-state.json")["datasets_staged"]
    assert datasets_staged == (role == "prefill")
    print(json.dumps({"role": role, "argv_sha256": digest(argv_file), "image": SGLANG_IMAGE,
                      "binary_matches": 23, "model_controls": 6, "checkpoint_shards_present": 142,
                      "dataset_files_verified": 8 if datasets_staged else 0,
                      "declared_chunked_prefill_size": int(command[command.index("--chunked-prefill-size")+1]),
                      "argv_validated": True, "role_service_started": False}, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    check = commands.add_parser("endpoints")
    check.add_argument("root", type=Path)
    check.add_argument("role", choices=("prefill", "decode"))
    check.add_argument("prefill_ip")
    check.add_argument("decode_ip")
    check = commands.add_parser("model")
    check.add_argument("recipe", type=Path)
    check.add_argument("search_roots", nargs="+", type=Path)
    check = commands.add_parser("datasets")
    check.add_argument("runtime", type=Path)
    check.add_argument("source", type=Path)
    check = commands.add_parser("rendered")
    check.add_argument("stage", type=Path)
    check.add_argument("role", choices=("prefill", "decode"))
    check.add_argument("attempt")
    args = vars(cli.parse_args())
    action = args.pop("action")
    {"endpoints": endpoints, "model": find_model, "datasets": stage_datasets, "rendered": rendered}[action](**args)


if __name__ == "__main__":
    main()
