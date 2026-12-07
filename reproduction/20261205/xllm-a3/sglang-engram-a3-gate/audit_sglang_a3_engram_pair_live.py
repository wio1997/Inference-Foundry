"""Record the actual Engram and QLI configuration of a paired service arm."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from prepare_sglang_a3_engram_gate_pair import KERNEL_MOUNT, LAYER_MOUNT


def inspect(stage, arm):
    name = (stage / arm / "name").read_text().strip()
    settings = json.loads((stage / "preflight.json").read_bytes())
    container, = json.loads(subprocess.check_output(["docker", "inspect", name], timeout=15))
    assert container["State"]["Running"] and container["Config"]["Labels"]["task18.run"] == name
    assert container["Image"] == "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
    environment = dict(flag.split("=", 1) for flag in container["Config"]["Env"] if "=" in flag)
    expected = {"SGLANG_NPU_FUSED_ENGRAM_GATE": "0" if arm == "original" else "1",
                "SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE": "0", "SGLANG_QLI_VIRTUAL_GROUP_FALLBACK": "1"}
    assert all(environment.get(name) == value for name, value in expected.items())
    modules = {}
    for destination, key in ((LAYER_MOUNT, "engram_sha256"), (KERNEL_MOUNT, "engram_gate_sha256")):
        mount, = (item for item in container["Mounts"] if item["Destination"] == destination)
        assert not mount["RW"]
        modules[key] = sha256(Path(mount["Source"]).read_bytes()).hexdigest()
        assert modules[key] == settings[key]
    return {"arm": arm, "image": container["Image"], "flags": expected, "mounted_source": modules}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("arm", choices=("original", "gate-enabled"))
    args = parser.parse_args()
    print(json.dumps(inspect(args.stage, args.arm), indent=2))
