"""Clone the measured spare-node control with two reviewed source changes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from prepare_fuseep_batch_validation import MODEL_SHA, WRAPPER_SHA, bind
from extend_fuseep_validation_to_mixed_dp import bind as extend
from prepare_fuseep_multi_prefill_dp_probe import expanded_wrapper

TARGETS = {
    "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py": MODEL_SHA,
    "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py": WRAPPER_SHA,
}
# These are the documented host-relocation changes from the original
# transfer, all covered separately by the scored control inputs manifest.
RELATIVE_STAGE_FILES = {"launch.sh", "launch-review.json", "name", "run_sglang_a3_tail_formal.sh"}


def read_manifest(path):
    return {name.removeprefix("./"): checksum
            for checksum, name in (line.split(maxsplit=1) for line in path.read_text().splitlines())}


def immutable_inputs(control, new, launch, audit_output):
    transfer = read_manifest(control / "transfer-files.sha256")
    effective = read_manifest(control / "inputs.sha256")
    for name in RELATIVE_STAGE_FILES:
        if name not in transfer or name not in effective:
            raise ValueError(f"Missing launch-level manifest binding: {name}")
    rows = dict(transfer)
    for key, value in effective.items():
        if key in rows and rows[key] != value and key not in RELATIVE_STAGE_FILES:
            raise ValueError(f"The launch manifest changes a transferred input: {key}")
        rows[key] = value
    for name, expected in sorted(rows.items()):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid relative stage input: {name}")
        from_path = control / relative
        from_path.resolve(strict=True).relative_to(control)
        if not from_path.is_file() or from_path.is_symlink() or digest(from_path) != expected:
            raise ValueError(f"The archived initial asset differs: {name}")
        to_path = new / relative
        to_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(from_path, to_path)
    for name in ("inputs.sha256", "transfer-files.sha256", "relocation-inputs.json"):
        shutil.copy2(control / name, new / name)

    # Retain only the verified compiler directory from the scored control.
    cache_prefix = "TRITON_CACHE_DIR="
    cache, = (Path(a[len(cache_prefix):]) for a in launch if a.startswith(cache_prefix))
    relative = Path("runtime") / cache.relative_to("/task")
    old_cache, new_cache = control / relative, new / relative
    old_cache.resolve(strict=True).relative_to(control)
    if any(f.is_symlink() for f in old_cache.rglob("*")):
        raise ValueError("The compiled seed contains a symlink")
    shutil.copytree(old_cache, new_cache, ignore=shutil.ignore_patterns("*.tmp", "*.lock"))

    # Startup writes these paths. Materialize their parent without copying
    # the receipts, parameter hit tables, or freeze markers from the control.
    (new / "runtime" / audit_output).parent.mkdir(parents=True, exist_ok=True)
    (new / "runtime" / "baseline" / "sglang").mkdir(parents=True, exist_ok=True)
    assert not (new / "runtime" / audit_output).exists()
    assert not list((new / "runtime").rglob("FROZEN.json"))
    return len(rows), sum(f.is_file() for f in new_cache.rglob("*"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage(control, new):
    review = json.loads((control / "launch-review.json").read_text())
    old = (control / "launch.sh").read_bytes()
    if digest(control / "launch.sh") != review["formal_launch_sha256"]:
        raise ValueError("Control launcher differs from its retained receipt")
    if any(new.iterdir()):
        raise ValueError("The candidate stage is not empty")
    launch = shlex.split(old.decode())
    if launch[:2] != ["docker", "run"]:
        raise ValueError("Unexpected control launcher entry")
    mapping_flag = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan_arg, = (a[len(mapping_flag):] for a in launch if a.startswith(mapping_flag))
    runtime = control / "runtime"
    plan_path = runtime / Path(plan_arg).relative_to("/task")
    mapping_plan = json.loads(plan_path.read_bytes())
    output = Path(mapping_plan["output_dir"]).relative_to("/task")
    if not output.parts or ".." in output.parts:
        raise ValueError("Unexpected mapping receipt output path")
    input_files, compile_seed_files = immutable_inputs(control, new, launch, output)

    locators = {}
    for i in range(1, len(launch)):
        if launch[i - 1] != "-v":
            continue
        host, inside, *flags = launch[i].split(":")
        source = Path(host)
        if source.is_relative_to(control):
            relocated = new / source.relative_to(control)
            if not relocated.exists() and source.is_dir():
                relocated.mkdir(parents=True)
            relocated.resolve(strict=True).relative_to(new)
            if inside in TARGETS:
                if flags != ["ro"] or digest(relocated) != TARGETS[inside] or inside in locators:
                    raise ValueError(f"Unexpected mounted control source for {inside}")
                locators[inside] = relocated
            launch[i] = ":".join([str(relocated), inside, *flags])
        elif inside in TARGETS:
            raise ValueError(f"The candidate cannot replace an external mount: {inside}")

    wrapper, model = (locators[k] for k in reversed(TARGETS))
    wrapper_text, model_text = bind(wrapper.read_text(), model.read_text())
    device_verified = expanded_wrapper(extend(wrapper_text))
    tested_digest = sha256(device_verified.encode()).hexdigest()
    if tested_digest != "52c9b5a6f573cd499a39b8d9aaaeaf0e5e58ea5268f681b90ab807b41e56573e":
        raise ValueError("Multi-Prefill wrapper differs from the EP16 measurement")
    message = "        if state.layers and not _reported_batch_guard:"
    first_mixed = "        if state.layers and sum(rows > 128 for rows in state.dp_rows) > 1 and not _reported_batch_guard:"
    if device_verified.count(message) != 1:
        raise ValueError("Expected the measured wrapper's single log site")
    measured = device_verified.replace(message, first_mixed, 1)
    any_prefill = "or not any(rows > _DECODE_MAX_PADDED_ROWS for rows in dp_rows)):"
    two_prefills = "or sum(rows > _DECODE_MAX_PADDED_ROWS for rows in dp_rows) != 2):"
    if measured.count(any_prefill) != 1:
        raise ValueError("Expected the canonical multi-Prefill receive predicate")
    measured = measured.replace(any_prefill, two_prefills, 1)
    recorded = []
    for source, changed in zip((wrapper, model), (measured, model_text)):
        base = digest(source)
        compile(changed, source.name, "exec")
        if source.is_symlink():
            raise ValueError("Refusing to overwrite a linked runtime source")
        source.write_text(changed)
        recorded.append({"path":source.relative_to(new).as_posix(), "base":base, "candidate":digest(source)})

    name = f"task18-sglang-two-prefill-{new.name.rsplit('.', 1)[-1]}"
    launch[launch.index("--name") + 1] = name
    name_index, = (i for i, arg in enumerate(launch) if arg.startswith("task18.run="))
    launch[name_index] = f"task18.run={name}"
    new_launch = new / "launch.sh"
    new_launch.write_text(shlex.join(launch) + "\n")
    (new / "name").write_text(name + "\n")
    review["formal_launch_sha256"] = digest(new_launch)
    (new / "launch-review.json").write_text(json.dumps(review, indent=2) + "\n")

    # The original manifest includes the launcher-level files. Pin the changed
    # runtime model as well, since it used to be covered by the archive snapshot.
    manifest = new / "inputs.sha256"
    rows = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines())
    changes = {"name", "launch.sh", "launch-review.json", *(r["path"] for r in recorded)}
    for path in changes:
        rows[path] = digest(new / path)
    manifest.write_text("".join(f"{rows[path]}  {path}\n" for path in sorted(rows)))
    subprocess.run(["sha256sum", "-c", "--strict", "--quiet", str(manifest)], cwd=new, check=True)
    subprocess.run(["bash", "-n", str(new_launch)], check=True)

    classified = shlex.split(old.decode())
    assert len(classified) == len(launch)
    for i, (before, after) in enumerate(zip(classified, launch)):
        if before == after or i in (name_index, launch.index("--name") + 1):
            continue
        assert launch[i - 1] == "-v" and before.replace(f"{control}/", f"{new}/", 1) == after
    assert not (new / "runtime/results/sglang").exists()
    assert not (new / "runtime" / output).exists()
    (new / "batch-validation-launch.json").write_text(json.dumps({
        "control_launch_sha256":sha256(old).hexdigest(), "candidate_launch_sha256":digest(new_launch),
        "same_serving_args":True,"same_model_mount":True,"changed_mounted_sources":recorded,
        "cleared_audit_output":f"/runtime/{output.as_posix()}/",
        "initial_manifest_files":input_files,"compile_seed_files":compile_seed_files,
        "copied_freeze_markers":0, "device_verified_wrapper_sha256":tested_digest,
        "wrapper_instrumentation":"Only two large Prefill DPs enter the measured algorithm. Other cohorts retain exact per-layer FuseEP.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.control.resolve(strict=True), args.output.resolve(strict=True))
