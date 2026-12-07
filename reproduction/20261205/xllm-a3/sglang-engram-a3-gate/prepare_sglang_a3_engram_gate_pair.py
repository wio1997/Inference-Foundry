"""Create a same-runtime cold 256K pair around the confirmed NPU Engram gate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil

from prepare_sglang_a3_engram_gate import ENGRAM, replace_once


LAYER_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/layers/engram.py"
KERNEL_MOUNT = "/sgl-workspace/sglang/python/sglang/kernels/ops/embeddings/engram_gate.py"


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def copy_replacing(path, source):
    pending = path.with_suffix(path.suffix + ".next")
    shutil.copyfile(source, pending)
    pending.replace(path)


def prepare(previous, graft, output):
    if (previous / "pair.exit").read_text().strip() != "0":
        raise ValueError("Expected the accepted QLI workspace-off comparison")
    control = previous / "selected-group"
    original = Path((control / "runtime.path").read_text().strip()).resolve(strict=True)
    original_name = (control / "name").read_text().strip()
    original_launch = shlex.split((control / "launch.sh").read_text())
    layer_mount, = [item for item in original_launch if item.split(":")[1:2] == [LAYER_MOUNT]]
    layer = Path(layer_mount.split(":", 1)[0])
    layer_inside = layer.relative_to(original)
    if checksum(layer) != ENGRAM:
        raise ValueError("The Engram layer differs from the timed Ascend preimage")
    flags = {"SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=0", "SGLANG_QLI_VIRTUAL_GROUP_FALLBACK=1"}
    if not flags <= set(original_launch):
        raise ValueError("The qualified QLI gate and route-workspace flags are absent")

    launches = []
    result = {}
    for arm, setting in (("original", "0"), ("gate-enabled", "1")):
        target = output / arm
        target.mkdir()
        runtime = target / "runtime"
        # Retain the immutable image inputs and stage new output directories.
        shutil.copytree(original, runtime, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "combined_qli_validation", "results", "client-tmp",
                                                     "server.log", "mixed-trace.*"))
        (runtime / "combined_qli_validation").mkdir()
        copy_replacing(runtime / layer_inside, graft / "engram.py")
        kernel_path = runtime / "compat/runtime/g31/engram_gate_a3.py"
        shutil.copyfile(graft / "engram_gate.py", kernel_path)
        name = f"task18-sglang-engram-{output.name.rsplit('.', 1)[-1]}-{arm}"
        argv = [item.replace(str(original), str(runtime)).replace(original_name, name) for item in original_launch]
        entry = argv.index("--entrypoint")
        argv[entry:entry] = ["-e", f"SGLANG_NPU_FUSED_ENGRAM_GATE={setting}", "-v", f"{kernel_path}:{KERNEL_MOUNT}:ro"]
        launch = target / "launch.sh"
        launch.write_text(shlex.join(argv) + "\n")
        (target / "name").write_text(name + "\n")
        (target / "runtime.path").write_text(str(runtime) + "\n")
        launches.append([item.replace(str(runtime), "<RUNTIME>").replace(name, "<CONTAINER>") for item in argv])
        result[arm] = {"launch_sha256": checksum(launch)}
    differences = [(x, y) for x, y in zip(*launches) if x != y]
    if len(launches[0]) != len(launches[1]) or differences != [("SGLANG_NPU_FUSED_ENGRAM_GATE=0", "SGLANG_NPU_FUSED_ENGRAM_GATE=1")]:
        raise ValueError("The pair differs in more than the NPU gate switch")
    (output / "model.path").write_bytes((previous / "model.path").read_bytes())
    runner = (previous / "run_sglang_qli_formal_pair.sh").read_text()
    runner = replace_once(runner, "for variant in original selected-group; do", "for variant in original gate-enabled; do")
    (output / "run_sglang_engram_gate_pair.sh").write_text(runner)
    return {"engine_scope": "cold 256K/C16, both arms use the qualified QLI group with FuseEP workspace off",
            "engram_sha256": checksum(graft / "engram.py"), "engram_gate_sha256": checksum(graft / "engram_gate.py"),
            "only_launch_difference": differences[0], "arms": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for folder in ("previous", "graft", "output"):
        parser.add_argument(folder, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(*(path.resolve(strict=True) for path in vars(args).values())), indent=2))
