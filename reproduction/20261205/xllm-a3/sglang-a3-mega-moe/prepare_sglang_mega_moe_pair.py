"""Stage the two cold 256K arms with a single routed-provider switch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil

from prepare_sglang_mega_moe_overlay import OPTION, prepare as prepare_overlay, replace_anchor


IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
BASE_RUNNER_HASH = "c57d5017bed89f987b97443a1d1308d3349236a2c8b7eb45cb0336953f7a73c6"
VARIANTS = ("original", "mega-moe")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def stage_pair(prior, output):
    original = prior / "original"
    source_runtime = Path((original / "runtime.path").read_text().strip()).resolve(strict=True)
    source_name = (original / "name").read_text().strip()
    source_launch = shlex.split((original / "launch.sh").read_text())
    source_runner = prior / "run_sglang_engram_gate_pair.sh"
    if checksum(source_runner) != BASE_RUNNER_HASH or IMAGE not in source_launch:
        raise ValueError("The source no longer uses the verified cold 256K launcher")
    if "SGLANG_NPU_FUSED_ENGRAM_GATE=0" not in source_launch:
        raise ValueError("Use the original arm of the Engram comparison")
    if any("SGLANG_DSV41_ROUTED_MEGA_MOE=" in token for token in source_launch):
        raise ValueError("The original launch already switches the provider")

    output.mkdir()
    overlay = output / "overlay"
    recipe = prepare_overlay(source_runtime, overlay)
    target_paths = {entry["container_path"] for entry in recipe["overlays"].values()}
    normalized = []
    launches = {}
    for enabled, variant in enumerate(VARIANTS):
        arm = output / variant
        runtime = arm / "runtime"
        shutil.copytree(
            source_runtime, runtime, symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "client-tmp", "server.log", "results",
                                         "mixed-trace.*", "combined_qli_validation"),
        )
        (runtime / "combined_qli_validation").mkdir()
        name = f"task18-sglang-mega-moe-{output.name.rsplit('.', 1)[-1]}-{variant}"
        argv = [token.replace(str(source_runtime), str(runtime)).replace(source_name, name)
                for token in source_launch]
        # Replace matching file mounts in place. Add the startup and helper
        # overrides after the enclosing runtime directory is mounted.
        provided = set()
        for index, token in enumerate(argv):
            if index and argv[index - 1] in ("-v", "--volume"):
                _, target, *_ = token.split(":")
                if target in target_paths:
                    file, = (key for key, value in recipe["overlays"].items()
                             if value["container_path"] == target)
                    argv[index] = f"{overlay / file}:{target}:ro"
                    provided.add(target)
        extra = ["-e", OPTION.removesuffix("1") + str(enabled)]
        for file, entry in recipe["overlays"].items():
            target = entry["container_path"]
            if target not in provided:
                extra.extend(("-v", f"{overlay / file}:{target}:ro"))
        entrypoint = argv.index("--entrypoint")
        argv[entrypoint:entrypoint] = extra
        for index, token in enumerate(argv):
            if index and argv[index - 1] in ("-v", "--volume"):
                host, *_ = token.split(":")
                if not Path(host).exists():
                    raise FileNotFoundError(f"Missing mount {Path(host).name}")
        normalized.append([token.replace(str(runtime), "<RUNTIME>").replace(name, "<CONTAINER>")
                           for token in argv])
        launch = arm / "launch.sh"
        launch.write_text(shlex.join(argv) + "\n")
        (arm / "name").write_text(name + "\n")
        (arm / "runtime.path").write_text(str(runtime) + "\n")
        launches[variant] = checksum(launch)

    left, right = normalized
    differences = [(a, b) for a, b in zip(left, right) if a != b]
    if len(left) != len(right) or differences != [(OPTION.removesuffix("1") + "0", OPTION)]:
        raise ValueError("The arms differ beyond the routed MegaMoE switch")
    runner = replace_anchor(source_runner.read_text(),
                            "for variant in original gate-enabled; do",
                            "for variant in original mega-moe; do")
    readiness = '    python3 "$recipe/check_ready.py" --engine sglang --container "$name" >"$arm/ready.json"\n'
    runner = replace_anchor(
        runner, readiness,
        readiness + '    python3 -B "$stage/audit_sglang_mega_moe_live.py" "$stage" "$variant" >"$arm/provider-live.json"\n',
    )
    (output / "run_pair.sh").write_text(runner)
    shutil.copyfile(Path(__file__).with_name("audit_sglang_mega_moe_live.py"),
                    output / "audit_sglang_mega_moe_live.py")
    for file in ("model.path", "acquire_910c_node.sh", "cold-data-qualification.json"):
        shutil.copyfile(prior / file, output / file)
    receipt = {
        "launch_sha256": launches,
        "only_launch_difference": differences[0],
        "overlay": recipe,
        "workload": {"input_tokens": 262144, "output_tokens": 1024, "concurrency": 16},
    }
    (output / "preflight.json").write_text(json.dumps(receipt, indent=2) + "\n")
    members = ["run_pair.sh", "audit_sglang_mega_moe_live.py", "model.path",
               "acquire_910c_node.sh", "cold-data-qualification.json",
               "preflight.json", "overlay/overlay.json"]
    members.extend(f"overlay/{file}" for file in recipe["overlays"])
    members.extend(f"{variant}/{file}" for variant in VARIANTS
                   for file in ("launch.sh", "runtime.path", "name"))
    (output / "preparation.sha256").write_text(
        "".join(f"{checksum(output / member)}  {member}\n" for member in members)
    )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_pair", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage_pair(args.prior_pair.resolve(strict=True), args.output.resolve()), indent=2))
