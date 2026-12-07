"""Verify the active SGLang routed-provider arm before cold scoring."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess


READY = re.compile(r"TASK18_SGLANG_MEGA_MOE_READY rank=(\d+) layers=(\d+) max_abs=([0-9.eE+-]+)")
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def inspect(stage, variant):
    arm = stage / variant
    name = (arm / "name").read_text().strip()
    expected = {"original": "0", "mega-moe": "1"}[variant]
    container, = json.loads(subprocess.check_output(["docker", "inspect", name], timeout=15))
    assert container["State"]["Running"] and container["Config"]["Labels"]["task18.run"] == name
    assert container["Image"] == IMAGE
    env = dict(flag.split("=", 1) for flag in container["Config"]["Env"] if "=" in flag)
    assert env["SGLANG_DSV41_ROUTED_MEGA_MOE"] == expected
    assert env["SGLANG_NPU_FUSED_ENGRAM_GATE"] == "0"
    assert env["SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE"] == "0"
    assert env["SGLANG_QLI_VIRTUAL_GROUP_FALLBACK"] == "1"
    receipt = json.loads((stage / "overlay/overlay.json").read_text())
    mounted = {}
    for name, file in receipt["overlays"].items():
        bind, = (item for item in container["Mounts"] if item["Destination"] == file["container_path"])
        assert not bind["RW"]
        measured = sha256(Path(bind["Source"]).read_bytes()).hexdigest()
        assert measured == file["sha256"]
        mounted[name] = measured
    runtime = Path((arm / "runtime.path").read_text().strip())
    initialization = {}
    with (runtime / "baseline/sglang/server.log").open(errors="replace") as stream:
        for line in stream:
            if found := READY.search(line):
                rank, layers, maximum = found.groups()
                initialization[int(rank)] = {"layers": int(layers), "max_abs": float(maximum)}
    wanted = set(range(16)) if expected == "1" else set()
    assert initialization.keys() == wanted
    assert all(row["layers"] == 40 for row in initialization.values())
    return {"variant": variant, "image": IMAGE, "routed_mega_moe": expected == "1",
            "mounted": mounted, "initialized": initialization}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("variant", choices=("original", "mega-moe"))
    args = cli.parse_args()
    print(json.dumps(inspect(args.stage, args.variant), indent=2))
