"""Prepare the measured SGLang runtime for an isolated 256K QLI score pair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil


DATASET = "96800fc0904f5bee2cd90bd9f9ae9ad934123eeef616c52a0b2cd303a67becaf"
KERNEL = "cadee829cb736ced134dac9d2f1c7d89c73c83582fe7daf4198a2ac1dccad3e3"
OVERLAY_FILES = (
    "qli_local_preparation.py", "qli_query_parallel.py",
    "qli_virtual_pages.py", "sglang_qli_restore_virtual_indices.py",
)
TRACE_FLAGS = {
    "SGLANG_QLI_NATIVE_SCORE_BAND", "SGLANG_QLI_VIRTUAL_CUTOFF_GUARD",
    "SGLANG_QLI_VIRTUAL_GROUP_FALLBACK", "SGLANG_QLI_VIRTUAL_PAGES",
    "SGLANG_QLI_VIRTUAL_PAGES_VERIFY", "SGLANG_QLI_VIRTUAL_PAGES_RECEIPTS_DIR",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def clean_environment(argv):
    result = []
    i = 0
    while i < len(argv):
        if argv[i] == "-e" and argv[i + 1].split("=", 1)[0] in TRACE_FLAGS:
            i += 2
        else:
            result.append(argv[i])
            i += 1
    return result


def prepare(source, overlay, wave_path, output):
    wave = json.loads(wave_path.read_bytes())
    assert wave["data_sha256"] == DATASET and wave["concurrency"] == 16
    assert len(wave["requests"]) == 32
    assert all((row["input_tokens"], row["output_tokens"]) == (262144, 1024) for row in wave["requests"])
    run = wave_path.parent.parent
    receipts = run / "events/qli-virtual-pages"
    guards = [json.loads(line) for p in receipts.glob("guard-rank-*.jsonl") for line in p.read_bytes().splitlines()]
    checks = [json.loads(line) for p in receipts.glob("rank-*.jsonl") for line in p.read_bytes().splitlines()]
    assert guards and checks and all(check["finalized_equal"] for check in checks)
    assert any(0 < row["dense_rows"] < row["rows"] for row in guards)
    device_object, = (source / "compat/vendor_strict_host_g2").rglob("VllmAscendQuantLightningIndexerV2_a62e5e790e85f062badac26da8b8fd96.o")
    assert digest(device_object) == KERNEL
    original_argv = clean_environment(json.loads((source / "fusion-launch-argv.json").read_bytes()))
    original_mount, = [arg.split(":", 1)[0] for arg in original_argv if arg.endswith(":/model:ro")]
    model = Path(original_mount).resolve(strict=True)
    normalized = []
    outputs = {}
    for arm_name in ("original", "selected-group"):
        arm = output / arm_name
        arm.mkdir()
        runtime = arm / "runtime"
        shutil.copytree(
            source, runtime, symlinks=True,
            ignore=shutil.ignore_patterns("mixed-trace.*", "__pycache__", "combined_qli_validation", "results", "client-tmp"),
        )
        (runtime / "combined_qli_validation").mkdir()
        assets = runtime / "assets-state.json"
        assert not assets.is_symlink()
        info = json.loads(assets.read_bytes())
        info["model"] = str(model)
        assets.write_text(json.dumps(info, indent=2) + "\n")
        name = "task18-sglang-qli-" + output.name.rsplit(".", 1)[-1] + "-" + arm_name
        args = [arg.replace(str(source), str(runtime)) for arg in original_argv]
        args[args.index("--name") + 1] = name
        normalized.append([arg.replace(str(runtime), "<RUNTIME>").replace(name, "<CONTAINER>") for arg in args])
        if arm_name == "selected-group":
            folder = runtime / "combined_qli"
            for file in OVERLAY_FILES:
                dest = folder / file
                assert not dest.is_symlink()
                shutil.copyfile(overlay / file, dest)
            pages = folder / "qli_virtual_pages.py"
            text = pages.read_text()
            verified_only = ('if _CUTOFF_GUARD and not _VIRTUAL_VERIFY:\n'
                             '    raise RuntimeError("The experimental cutoff guard requires strict QLI verification")\n')
            assert text.count(verified_only) == 1
            pages.write_text(text.replace(verified_only, ""))
            compile(pages.read_text(), str(pages), "exec")
            entry = args.index("--entrypoint")
            args[entry:entry] = [
                "-e", "SGLANG_QLI_VIRTUAL_PAGES=1", "-e", "SGLANG_QLI_VIRTUAL_CUTOFF_GUARD=1",
                "-e", "SGLANG_QLI_VIRTUAL_GROUP_FALLBACK=1",
            ]
        for i, arg in enumerate(args):
            if arg == "-v":
                assert Path(args[i + 1].split(":", 1)[0]).exists()
        args[2:2] = ["--label", "task=TASK-18", "--label", f"task18.run={name}"]
        launch = arm / "launch.sh"
        launch.write_text(shlex.join(args) + "\n")
        (arm / "name").write_text(name + "\n")
        (arm / "runtime.path").write_text(str(runtime) + "\n")
        outputs[arm_name] = {"launch_sha256": digest(launch)}
    assert normalized[0] == normalized[1]
    (output / "model.path").write_text(str(model) + "\n")
    return {"diagnostic_wave_sha256": digest(wave_path), "guard_calls": len(guards),
            "matched_base_launch": True, "arms": outputs}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "overlay", "wave", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    print(json.dumps(prepare(args.source, args.overlay, args.wave, args.output), indent=2))
