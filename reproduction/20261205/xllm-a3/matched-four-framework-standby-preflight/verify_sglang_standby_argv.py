"""Rebind only the recorded hosts' file paths and the owned container name."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex

from collect_sglang_standby_assets import native_files_for


IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
MEASURED_LAUNCH = {
    "stock": ("20261205T040006Z_sglang", "5ca3ce437280074d6ccbfe7334715b434ce0f8ec02009fcc39a04c31e863625a"),
    "fusion": ("20261205T233358Z_sglang", "92668c2a904d8b84ad07cb3677309b45da14b64eab4bda3b68ac167a380f049c"),
}
DONORS = ("SGLANG_NPU_ENGRAM_LOOKUP_PREFETCH=1", "SGLANG_NPU_FUSEEP_ROUTE_WORKSPACE=1")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rewrite(runtime, model, arm):
    raw = (runtime / "measured-launch.sh").read_bytes()
    source_run, old_sha = MEASURED_LAUNCH[arm]
    assert hashlib.sha256(raw).hexdigest() == old_sha
    args = shlex.split(raw.decode())
    assert args[:2] == ["docker", "run"] and args[args.index("--entrypoint") + 2] == IMAGE
    enabled = {flag for flag in DONORS if flag in args}
    assert enabled == (set(DONORS) if arm == "fusion" else set())
    static = [item for i, item in enumerate(args) if i and args[i - 1] == "-v"]
    original = {parts[1]: Path(parts[0]) for v in static if (parts := v.split(":"))}
    old_runtime, old_model = original["/task"], original["/model"]
    translated = []
    translated_mounts = {}
    for index, value in enumerate(args):
        previous = args[index - 1] if index else None
        if previous == "--name":
            value = f"task18-sglang-standby-{arm}-preflight"
        elif previous == "-v":
            source, destination, *options = value.split(":")
            path = Path(source)
            if path == old_runtime or old_runtime in path.parents:
                path = runtime / path.relative_to(old_runtime)
            elif path == old_model or old_model in path.parents:
                path = model / path.relative_to(old_model)
            assert path.exists(), path.name
            translated_mounts[destination] = path
            value = ":".join((str(path), destination, *options))
        translated.append(value)
    assert translated_mounts["/task"] == runtime
    assert translated_mounts["/model"] == model
    command = shlex.split(translated[-1].split("exec python3 -m sglang.launch_server", 1)[1])
    for flag, want in (("--tp-size", "16"), ("--dp-size", "4"), ("--ep-size", "16"),
                       ("--max-running-requests", "16"), ("--context-length", "270336"),
                       ("--kv-cache-dtype", "bfloat16"), ("--speculative-num-draft-tokens", "5")):
        assert command.count(flag) == 1 and command[command.index(flag) + 1] == want, flag

    pins = json.loads((runtime / "asset-plan.json").read_bytes())["files"]
    for rel, expected in pins.items():
        assert digest(runtime / rel) == expected, rel
    native = {
        str(relative): digest(runtime / relative)
        for relative in sorted(native_files_for(runtime, translated))
    }
    new = runtime / "standby-launch-argv.json"
    new.write_text(json.dumps(translated, indent=2) + "\n")
    print(json.dumps({"arm": arm, "measured_run": source_run, "measured_launch_sha256": old_sha,
                      "preflight_argv_sha256": digest(new), "runtime_image": IMAGE,
                      "asset_plan_files_verified": len(pins), "used_measured_launch_flags": True,
                      "native_assets": native,
                      "engram_prefetch": arm == "fusion", "fuseep_workspace": arm == "fusion",
                      "model_service_started": False}, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("arm", choices=MEASURED_LAUNCH)
    args = cli.parse_args()
    rewrite(args.runtime.resolve(strict=True), args.model.resolve(strict=True), args.arm)


if __name__ == "__main__":
    main()
