"""Add a receive-skew observer to the admitted cold-128K launcher."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from dp_sync_shm import SharedExchange
from stage_cold64_mixed_diagnostic import IMAGE
from stage_cold128_prefill_trace import LIBRARY, PINS, copy_inputs
from stage_fuseep_batch_validation_formal import digest, read_manifest


ACCEPTED = "d12619dd84ebb7c6698d9181bbf905f7be1389aae9b590f99a4fed05b366d9f2"
WRAPPER = "2fb809b94598e962f36dbb527adb818ebae03a19a3fa2a2d91fea7e7fed50b30"
WRAPPER_MOUNT = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
OBSERVER = "cold128_fuseep_rank_observer.py"


def bind(text):
    replacements = (
        ("from pathlib import Path\n", "from pathlib import Path\nimport cold128_fuseep_rank_observer as _fuseep_skew\n"),
        ("    global_tokens = get_dp_global_num_tokens()\n", """    global_tokens = get_dp_global_num_tokens()
    skew_sample = None
    if routing_contract == (400, 6):
        skew_sample = _fuseep_skew.sample(layer.layer_id, global_tokens, group.rank(),
                                          get_is_extend_in_batch(), hidden_states.shape[0])
"""),
        ("        torch.ops.sglang_dsv41_fused.dispatch(\n", """        skew_before = _fuseep_skew.before_dispatch(skew_sample, capacity)
        torch.ops.sglang_dsv41_fused.dispatch(
"""),
        ("            out, counts,\n        )\n    return out\n", """            out, counts,
        )
        _fuseep_skew.after_dispatch(skew_sample, skew_before, ids, active, counts)
    return out
"""),
    )
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f"Unexpected FuseEP source near {old[:60]!r}")
        text = text.replace(old, new, 1)
    compile(text, "fuseep_dsv41.py", "exec")
    return text


def prepare(reference, candidate, observer=None, placement=None):
    if any(candidate.iterdir()) or (reference / "formal.exit").read_text().strip() != "0":
        raise ValueError("Use a fresh output and an admitted reference")
    accepted, = (reference / "runtime/results/sglang").glob("*/accepted_phases.json")
    if digest(accepted) != ACCEPTED or any(digest(reference / name) != checksum for name, checksum in PINS.items()):
        raise ValueError("The admitted 128K reference differs")
    original = shlex.split((reference / "launch.sh").read_text())
    assert original[:2] == ["docker", "run"] and IMAGE in original
    mapping = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (Path(arg.removeprefix(mapping)).relative_to("/task") for arg in original if arg.startswith(mapping))
    plan_data = json.loads((reference / "runtime" / plan).read_bytes())
    output = Path(plan_data["output_dir"]).relative_to("/task")
    files, seeds = copy_inputs(reference, candidate, original, output)

    (candidate / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    changed = []
    if observer:
        (candidate / "runtime/fuseep-rank-skew").mkdir()
        overlay = candidate / "fuseep-skew-overlay"
        overlay.mkdir()
        copyfile(observer, overlay / OBSERVER)
        changed.append(overlay / OBSERVER)

    args = original.copy()
    mount_count = 0
    for i, item in enumerate(original[1:], 1):
        if original[i - 1] != "-v":
            continue
        host, dest, *mode = item.split(":")
        path = Path(host)
        if dest == WRAPPER_MOUNT:
            if mode != ["ro"] or digest(path) != WRAPPER:
                raise ValueError("The selected FuseEP source differs")
            copy = candidate / path.relative_to(reference)
            if observer:
                copy = overlay / path.name
                copy.write_text(bind(path.read_text()))
                changed.append(copy)
            wrapper_after = digest(copy)
            mount_count += 1
        elif path.is_relative_to(reference):
            copy = candidate / path.relative_to(reference)
            if path.is_dir():
                copy.mkdir(parents=True, exist_ok=True)
            copy.resolve(strict=True).relative_to(candidate)
        else:
            continue
        args[i] = ":".join((str(copy), dest, *mode))
    assert mount_count == 1 and args[-1] == original[-1]

    shm = candidate / "runtime/dp-sync-shm"
    library, state = shm / "libdp_sync_shm.so", shm / "exchange.bin"
    assert digest(library) == LIBRARY and not state.exists()
    exchange = SharedExchange(library, state, 16, 13, create=True)
    exchange.close()

    placement_details = {}
    if placement:
        if observer:
            raise ValueError("Use an uninstrumented launch to score expert placement")
        mapping = Path(plan_data["mapping_path"])
        command = shlex.split(original[-1])
        assert command[command.index("--init-expert-location") + 1] == str(mapping)
        placement_path = candidate / "runtime" / mapping.relative_to("/task")
        old = json.loads(placement_path.read_bytes())
        assert digest(placement_path) == plan_data["mapping_sha256"]
        new = json.loads(placement.read_bytes())
        if set(new) != {"physical_to_logical_map"}:
            raise ValueError("Unexpected placement schema")
        before = old["physical_to_logical_map"]
        after = new["physical_to_logical_map"]
        assert len(before) == len(after) == 40
        changed_slots = {}
        for layer, (a, b) in enumerate(zip(before, after)):
            assert len(a) == len(b) == 400 and all(type(x) is int for x in b) and set(b) == set(range(384))
            if a != b:
                if layer >= 20:
                    raise ValueError("Placement modifies a layer outside the calibrated Prefill set")
                changed_slots[str(layer)] = sum(x != y for x, y in zip(a, b))
        if not changed_slots:
            raise ValueError("Placement is identical to the control")
        copyfile(placement, placement_path)
        plan_file = candidate / "runtime" / plan
        plan_data["mapping_sha256"] = candidate_digest = digest(placement_path)
        plan_file.write_text(json.dumps(plan_data, indent=2) + "\n")
        changed.extend((placement_path, plan_file))
        placement_details = {"evaluated_placement_sha256": candidate_digest, "changed_slots_by_layer": changed_slots}

    purpose = "fuseep-skew" if observer else ("expert-placement" if placement else "expert-placement-control")
    label = f"task18-sglang-cold128-{purpose}-{candidate.name.rsplit('.', 1)[-1]}"
    args[args.index("--name") + 1] = label
    index, = (i for i, arg in enumerate(args) if arg.startswith("task18.run="))
    args[index] = f"task18.run={label}"
    if observer:
        args[args.index(IMAGE):args.index(IMAGE)] = ["-v", f"{overlay / OBSERVER}:/sgl-workspace/sglang/python/{OBSERVER}:ro"]
    (candidate / "name").write_text(label + "\n")
    launcher = candidate / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    review = candidate / "launch-review.json"
    details = json.loads(review.read_bytes())
    details["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(details, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (candidate / "name", launcher, review, *changed):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[p]}  {p}\n" for p in sorted(entries)))
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], cwd=candidate, check=True)
    subprocess.run(["bash", "-n", launcher], check=True)
    return {"reference_launch_sha256": PINS["launch.sh"], "reference_accepted_sha256": ACCEPTED,
            "candidate_launch_sha256": digest(launcher), "observer_sha256": digest(overlay / OBSERVER) if observer else None,
            "wrapper_before_sha256": WRAPPER, "wrapper_after_sha256": wrapper_after,
            "mapping_sha256": plan_data["mapping_sha256"], "mapping_audit_dir": output.as_posix(),
            "immutable_files": files, "compile_seed_files": seeds,
            "scope": "The serving command and model are fixed. No extra collective.",
            **placement_details}


def seed_bootstrap(candidate, bootstrap, launch):
    status = (bootstrap / "formal.exit").read_text().strip()
    if status not in {"0", "1"}:
        raise ValueError("Expected a terminal bootstrap from this diagnostic recipe")
    prior = json.loads((bootstrap.parent / "diagnostic-launch.json").read_bytes())
    for name in ("reference_launch_sha256", "wrapper_after_sha256"):
        assert prior[name] == launch[name]
    if status == "1":
        assert prior["observer_sha256"] == launch["observer_sha256"]
    launch["reused_bootstrap_compile_files"] = copy_startup_cache(candidate, bootstrap)


def copy_startup_cache(candidate, bootstrap):
    receipt = {}
    for name in ("compat/probe_g5/home/.cache/torch_extensions/py312_cpu", "serve_g30/cache/ccache"):
        source = bootstrap / "runtime" / name
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink in {name}")
            if not path.is_file() or path.name == "lock" or path.suffix in (".lock", ".tmp"):
                continue
            rel = path.relative_to(bootstrap)
            dest = candidate / rel
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(path, dest)
            receipt[rel.as_posix()] = digest(dest)
    (candidate / "startup-compile-cache.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return len(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "observer"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--bootstrap", type=Path)
    args = parser.parse_args()
    reference, candidate, observer = (value.resolve(strict=True) for value in (args.reference, args.candidate, args.observer))
    launch = prepare(reference, candidate, observer)
    if args.bootstrap:
        seed_bootstrap(candidate, args.bootstrap.resolve(strict=True), launch)
    print(json.dumps(launch, indent=2))
