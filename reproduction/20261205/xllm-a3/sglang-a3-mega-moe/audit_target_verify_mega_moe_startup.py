"""Audit active SGLang overlays, EP16 preflight and target graph capture."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess


ENV_KEYS = ("SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY", "SGLANG_DSV41_ROUTED_MEGA_MOE")
READY = re.compile(r"TASK18_SGLANG_MEGA_MOE_READY rank=(\d+) layers=(\d+) max_abs=([0-9.eE+-]+)")
BEGIN = re.compile(r"EP(\d+) [^\n]*?Capture target verify NPU graph begin\. [^\n]*?num_tokens_per_req=5")
END = re.compile(r"EP(\d+) [^\n]*?Capture target verify NPU graph end")


def audit(stage, overlay_receipt):
    name = (stage / "name").read_text().strip()
    manifest = json.loads(overlay_receipt.read_bytes())
    container, = json.loads(subprocess.check_output(["docker", "inspect", name], timeout=15))
    if (not container["State"]["Running"]
            or container["Config"]["Labels"].get("task18.run") != name):
        raise ValueError("Expected the task's live candidate container")
    env = dict(item.split("=", 1) for item in container["Config"]["Env"] if "=" in item)
    if any(env.get(key) != "1" for key in ENV_KEYS):
        raise ValueError("The candidate's two graph-only provider switches are required")
    mounts = {item["Destination"]: item for item in container["Mounts"]}
    hashes = {}
    for filename, artifact in manifest["overlays"].items():
        mount = mounts[artifact["container_path"]]
        value = sha256(Path(mount["Source"]).read_bytes()).hexdigest()
        if mount["RW"] or value != artifact["sha256"]:
            raise ValueError(f"Unexpected mounted artifact for {filename}")
        hashes[filename] = value
    log = (stage / "runtime/baseline/sglang/server.log").read_bytes()
    text = log.decode(errors="replace")
    ready = [{"rank": int(rank), "layers": int(layers), "max_abs": float(error)}
             for rank, layers, error in READY.findall(text)]
    ranks = set(range(16))
    begin = Counter(map(int, BEGIN.findall(text)))
    end = Counter(map(int, END.findall(text)))
    if len(ready) != 16 or {row["rank"] for row in ready} != ranks or any(row["layers"] != 40 for row in ready):
        raise ValueError("The 16-rank, 40-layer numerical preflight is incomplete")
    if set(begin) != ranks or set(end) != ranks:
        raise ValueError("The full target verify capture is not yet witnessed")
    return {
        "scope": "Live mount and startup evidence. Capture logs do not establish direct device-op replay coverage.",
        "fixed_image": container["Image"],
        "read_only_overlay_sha256": hashes,
        "verified_environment": {key: env[key] for key in ENV_KEYS},
        "ep16_weight_preflight": ready,
        "target_verify_width5_start_counts": dict(begin),
        "target_verify_end_counts": dict(end),
        "log_prefix_bytes": len(log),
        "log_prefix_sha256": sha256(log).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("overlay_receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.stage, args.overlay_receipt), indent=2))
