"""Package and restore the admitted cold-128K launch and its compact variant."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shlex
from shutil import copy2, copytree
import subprocess
import tarfile

import fix_local_query_shadow_gate as shadow
from rebind_local_query_peer_pair import MODEL_INDEX, rebind
import stage_compact_prefill as compact
import stage_local_prefill_query as resident


TIER = 131072
REFERENCE = {
    "launch.sh": "7ec19f77ea25eb09015ff0b0cfca37cbd045af5aefaed4a8b4578c0d6ac0817a",
    "inputs.sha256": "0e2880cd470808dab33a43dd570337f23f4d89b0e3d4af95fcdacbc827296059",
    "fixed-answer-131072.json": "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a",
}
ACCEPTED = "d12619dd84ebb7c6698d9181bbf905f7be1389aae9b590f99a4fed05b366d9f2"
MODEL_SHA = "fc1bc05316946bd9cce4d9b127246aa6ec60e22d6a46ba93cbe81ee87e467dbe"
LOCAL_MODEL_SHA = "7009788331d84c9e83c33fa2fe67739535096f518934bec6a4d9eacf7cda27ff"
COMPACT_MODEL_SHA = "a07c67c23a5062b300bbf6b88327d7507aedbdc8754ec43079a7d611af4fd6f0"
MODEL_DESTINATION = Path("/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py")
DATA = re.compile(r"runtime/datasets/(?:formal|warmup)_input_(?:32768|65536|131072|262144)\.jsonl")
SHM_LIBRARY = "e2dd6c26f4917b51796e2fb26a2f358627875ba084c2e5eadf69bf4efd9e2486"
STOCK_CHECK = """for name, expected in smoke['overlay_sha256'].items():
    assert hashlib.sha256((Path('overlay') / name).read_bytes()).hexdigest() == expected
"""
CANDIDATE_CHECK = """transition = json.loads(Path('cold128-compact-transition.json').read_bytes())
backend = 'a3_backend_candidate.py'
assert smoke['overlay_sha256'][backend] == transition['control_backend_sha256']
for name, expected in smoke['overlay_sha256'].items():
    if name == backend:
        expected = transition['candidate_backend_sha256']
    assert hashlib.sha256((Path('overlay') / name).read_bytes()).hexdigest() == expected
"""


def digest(path):
    state = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            state.update(block)
    return state.hexdigest()


def manifest(path):
    return {name.removeprefix("./"): value
            for value, name in (line.split(maxsplit=1) for line in path.read_text().splitlines())}


def export(source, recipe, output):
    assert (source / "formal.exit").read_text().strip() == "0"
    assert all(digest(source / name) == observed for name, observed in REFERENCE.items())
    accepted, = source.glob("runtime/results/sglang/*/accepted_phases.json")
    assert digest(accepted) == ACCEPTED
    launch = shlex.split((source / "launch.sh").read_text())
    files = {**manifest(source / "transfer-files.sha256"), **manifest(source / "inputs.sha256")}
    files.update({name: digest(source / name) for name in
                  ("transfer-files.sha256", "inputs.sha256", "relocation-inputs.json")})
    cache, = (Path(word.removeprefix("TRITON_CACHE_DIR=")).relative_to("/task") for word in launch
              if word.startswith("TRITON_CACHE_DIR="))
    runtime_cache = source / "runtime" / cache
    seeds = [path for path in runtime_cache.rglob("*") if path.is_file() and path.suffix not in (".tmp", ".lock")]
    files.update({path.relative_to(source).as_posix(): digest(path) for path in seeds})
    directories = set()
    originals = []
    for idx, arg in enumerate(launch):
        if not idx or launch[idx - 1] != "-v":
            continue
        host, inside, *_ = arg.split(":")
        path = Path(host)
        if path.is_relative_to(source):
            relative = path.relative_to(source).as_posix()
            if path.is_dir():
                directories.add(relative)
            else:
                assert relative in files
        else:
            assert inside in ("/model", "/usr/local/Ascend/driver", "/usr/local/Ascend/firmware", "/usr/local/dcmi",
                              "/usr/local/sbin", "/etc/ascend_install.info")
        originals.append(inside)
    required_inputs = {name: pin for name, pin in files.items() if DATA.fullmatch(name)}
    assert len(required_inputs) == 8 and len(seeds) > 0
    assert all((source / name).resolve(strict=True).is_relative_to(source) and not (source / name).is_symlink()
               and digest(source / name) == pin for name, pin in files.items())
    assert not any(Path(name).name in ("FROZEN.json", "ARMED", "exchange.bin") for name in files)
    seed_receipts = {path.relative_to(source).as_posix(): files[path.relative_to(source).as_posix()] for path in seeds}
    auxiliary = {
        role: {path.relative_to(folder).as_posix(): digest(path) for path in sorted(folder.rglob("*"))
               if path.is_file() and not path.is_symlink()}
        for role, folder in (("smoke-reference", source / "smoke-reference"), ("readiness-recipe", recipe))
    }
    metadata = {"files": files, "datasets": required_inputs, "mount_dirs": sorted(directories),
                "compile_seed_sha256": seed_receipts, "reference": REFERENCE, "accepted_sha256": ACCEPTED,
                "auxiliary_files": auxiliary, "mount_count": len(originals)}
    raw = json.dumps(metadata, indent=2).encode()
    pending = output.with_suffix(".next")
    with tarfile.open(pending, "w:gz") as tar:
        for name in sorted(directories):
            tar.add(source / name, arcname="control/" + name, recursive=False)
        for name in sorted(files.keys() - required_inputs.keys()):
            tar.add(source / name, arcname="control/" + name, recursive=False)
        for role, folder in (("smoke-reference", source / "smoke-reference"), ("readiness-recipe", recipe)):
            for name in auxiliary[role]:
                tar.add(folder / name, arcname=role + "/" + name, recursive=False)
        entry = tarfile.TarInfo("archive-manifest.json")
        entry.size, entry.mode = len(raw), 0o600
        tar.addfile(entry, io.BytesIO(raw))
    pending.replace(output)
    return {"archive_sha256": digest(output), "archive_bytes": output.stat().st_size,
            "selected_files": len(files), "compiled_seeds": len(seeds), "datasets": len(required_inputs)}


def _state(stage):
    path = stage / "runtime" / "dp-sync-shm"
    library = path / "libdp_sync_shm.so"
    assert digest(library) == SHM_LIBRARY
    assert not (path / "exchange.bin").exists()
    from runpy import run_path
    shared = run_path(str(path / "dp_sync_shm.py"))["SharedExchange"]
    exchange = shared(library, path / "exchange.bin", 16, 13, create=True)
    exchange.close()


def _candidate(stage, baseline):
    launch = shlex.split((stage / "launch.sh").read_text())
    mounts = {}
    for i, value in enumerate(launch):
        if i and launch[i-1] == "-v":
            host, inside, *_ = value.split(":")
            mounts[Path(inside)] = Path(host)
    model = mounts[MODEL_DESTINATION]
    backend = stage / resident.BACKEND
    pythonpath, = (value.removeprefix("PYTHONPATH=").split(":")
                   for value in launch if value.startswith("PYTHONPATH="))
    exchange = None
    for entry in pythonpath:
        module = Path(entry) / "smla_query_parallel.py"
        wrapped = [point for point in mounts if module.is_relative_to(point)]
        if wrapped:
            mount = max(wrapped, key=lambda point: len(point.parts))
            file = mounts[mount] / module.relative_to(mount)
            if file.is_file():
                exchange = file
                break
    assert exchange is not None
    assert all(path.resolve(strict=True).is_relative_to(stage) and not path.is_symlink()
               for path in (model, backend, exchange))
    assert digest(model) == MODEL_SHA and digest(backend) == resident.PINS[resident.BACKEND]
    assert digest(exchange) == resident.PINS[resident.SHARD]
    source = resident.model_code(model.read_text())
    assert sha256(source.encode()).hexdigest() == LOCAL_MODEL_SHA
    model_code = compact.model_code(source)
    assert sha256(model_code.encode()).hexdigest() == COMPACT_MODEL_SHA
    local_backend = resident.backend_code(backend.read_text())
    backend_code = shadow.render(compact.backend_code(local_backend), "compact")
    exchange_code = compact.shard_code(resident.shard_code(exchange.read_text()))
    changes = {}
    for path, code in ((model, model_code), (backend, backend_code), (exchange, exchange_code)):
        compile(code, path.name, "exec")
        path.write_text(code)
        changes[path.relative_to(stage).as_posix()] = digest(path)
    controller = stage / "run_sglang_a3_tail_formal.sh"
    controller.write_text(compact.once(controller.read_text(), STOCK_CHECK, CANDIDATE_CHECK))
    transition = stage / "cold128-compact-transition.json"
    transition.write_text(json.dumps({"control_backend_sha256":resident.PINS[resident.BACKEND],
                                      "candidate_backend_sha256":digest(backend)}, indent=2) + "\n")
    launcher, review = stage / "launch.sh", stage / "launch-review.json"
    original = shlex.split((baseline / "launch.sh").read_text())
    assert launch[-1] == original[-1]
    idx = launch.index(resident.IMAGE)
    launch[idx:idx] = ["-e", resident.FLAG, "-e", compact.FLAG]
    launcher.write_text(shlex.join(launch) + "\n")
    r = json.loads(review.read_bytes())
    r["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(r, indent=2) + "\n")
    target = stage / "inputs.sha256"
    pins = manifest(target)
    pins.update(changes)
    for path in (launcher, review, controller, transition):
        pins[path.name] = digest(path)
    target.write_text("".join(f"{pins[name]}  {name}\n" for name in sorted(pins)))
    return changes


def restore(archive, root, dataset, model):
    assert not any(root.iterdir())
    assert digest(model / "quant_model_weights.safetensors.index.json") == MODEL_INDEX
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        assert all((root / m.name).resolve().is_relative_to(root) and (m.isdir() or m.isfile()) for m in members)
        bundle.extractall(root, members)
    catalog = json.loads((root / "archive-manifest.json").read_bytes())
    assert catalog["reference"] == REFERENCE and catalog["accepted_sha256"] == ACCEPTED
    control, candidate = root / "control", root / "candidate"
    for relative, pin in catalog["datasets"].items():
        assert DATA.fullmatch(relative)
        source = dataset / Path(relative).name
        assert digest(source) == pin
        dest = control / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, dest)
    assert all(digest(control / name) == pin for name, pin in catalog["files"].items())
    for role, files in catalog["auxiliary_files"].items():
        assert all(digest(root / role / name) == pin for name, pin in files.items())
    copytree(control, candidate)
    for path in (control, candidate):
        rebind(path, model, {"candidate_launch_sha256":REFERENCE["launch.sh"]})
    changed = _candidate(candidate, control)
    for path in (control, candidate):
        (path / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
        _state(path)
        subprocess.run(["sha256sum", "-c", "--strict", "--quiet", "inputs.sha256"], cwd=path, check=True)
        subprocess.run(["bash", "-n", "launch.sh"], cwd=path, check=True)
        subprocess.run(["bash", "-n", "run_sglang_a3_tail_formal.sh"], cwd=path, check=True)
    start = shlex.split((candidate / "launch.sh").read_text())[-1]
    assert start == shlex.split((control / "launch.sh").read_text())[-1]
    proof = {"profile":TIER, "reference_accepted_sha256":ACCEPTED, "reference_launch_sha256":REFERENCE["launch.sh"],
             "archive_sha256":digest(archive), "frozen_datasets":len(catalog["datasets"]),
             "compile_seeds":len(catalog["compile_seed_sha256"]),
             "candidate_sources":changed, "control_launch_sha256":digest(control / "launch.sh"),
             "candidate_launch_sha256":digest(candidate / "launch.sh"),
             "serving_arguments_unchanged":True}
    (root / "cold128-pair-proof.json").write_text(json.dumps(proof, indent=2) + "\n")
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    for name, paths in (("export", ("source", "recipe", "output")), ("restore", ("archive", "root", "dataset", "model"))):
        sub = cmds.add_parser(name)
        for path in paths:
            sub.add_argument(path, type=Path)
    opts = vars(p.parse_args())
    fn = {"export":export, "restore":restore}[opts.pop("command")]
    print(json.dumps(fn(**{key: path.resolve() for key, path in opts.items()}), indent=2))
