"""Stage the 128K scored recipe with the independently initialized 32-row SWA tail."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from prepare_cold32_swa_tail_small_context import HC_SHARD_SHA, OUTPUTS, SWITCH, render, verify_helper
from stage_fuseep_batch_validation_formal import digest, immutable_inputs, read_manifest


PINS = {
    "launch.sh": "ad48af8b6d2883773293ce78fa30824c066b89b171815a22b6a4770975a5cca3",
    "inputs.sha256": "51206f54a107aa9eadd76f52f038c4bf5dea5638a6bb5b9659bc3143e73be553",
    "fixed-answer-131072.json": "a4e3ff1eaa16779c2bb71fd99268de66117af849acd5528439996d7604216f0a",
}
ACCEPTED = "b6ecccedc7dda2e70628c3e1c647a1dc793c19ab4312241af4c67cc4b71e748c"
ROUTER = "runtime/refill_route/balanced_refill.py"
REVIEWED_ROUTER = {
    ROUTER: (
        "e85083c8c667e8868575b59546cc25f4e43a5fd9dd358cde151427787396117b",
        "5c68bf2f53a90e2b9bc910a65f52165651ba63f8b247076ff405c1529274f0b1",
    )
}


def mounts(argv):
    return {
        i: (Path(src), Path(dest), mode)
        for i, item in enumerate(argv)
        if i and argv[i - 1] == "-v"
        for src, dest, *mode in [item.split(":")]
    }


def check_hc_import(argv, volume_args):
    pythonpath, = (v.removeprefix("PYTHONPATH=") for v in argv if v.startswith("PYTHONPATH="))
    by_destination = {dest: src for src, dest, _ in volume_args.values()}
    for entry in pythonpath.split(":"):
        module = Path(entry) / "hc_row_shard.py"
        for dest in sorted(by_destination, key=lambda path: len(path.parts), reverse=True):
            if module.is_relative_to(dest):
                real = by_destination[dest] / module.relative_to(dest)
                if real.is_file():
                    assert digest(real) == HC_SHARD_SHA
                    return
                break
    raise ValueError("Cannot resolve the scored HC helper in the launcher")


def stage(reference, candidate):
    assert (reference / "formal.exit").read_text().strip() == "0"
    assert all(digest(reference / name) == check for name, check in PINS.items())
    accepted, = reference.glob("runtime/results/sglang/*/accepted_phases.json")
    assert digest(accepted) == ACCEPTED
    assert not any(candidate.iterdir())
    argv = shlex.split((reference / "launch.sh").read_text())
    assert "SGLANG_DSV41_ROUTED_MEGA_MOE=0" in argv
    assert "SGLANG_NPU_MHC_ROW_SHARD=1" in argv and not any(v.startswith(SWITCH + "=") for v in argv)
    assert "--enable-dynamic-batch-tokenizer" in shlex.split(argv[-1])
    assert "--enable-decoder-swa-bounded-replay" in shlex.split(argv[-1])
    volume_args = mounts(argv)
    check_hc_import(argv, volume_args)
    sources = {}
    for source, dest, mode in volume_args.values():
        name = dest.name
        if name in OUTPUTS:
            assert mode == ["ro"] and source.is_relative_to(reference) and name not in sources
            sources[name] = source.read_bytes()
    assert set(sources) == set(OUTPUTS)
    emitted = render(*(sources[name] for name in OUTPUTS))
    fixture_cases = verify_helper(emitted[OUTPUTS.index("fuseep_dsv41.py")])

    prefix = "SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan, = (Path(v.removeprefix(prefix)).relative_to("/task") for v in argv if v.startswith(prefix))
    output = Path(json.loads((reference / "runtime" / plan).read_bytes())["output_dir"]).relative_to("/task")
    inputs, seeds = immutable_inputs(reference, candidate, argv, output,
                                     reviewed_overrides=REVIEWED_ROUTER)
    (candidate / "runtime/baseline/sglang").mkdir(parents=True, exist_ok=True)
    overlay = candidate / "swa-tail-overlay"
    overlay.mkdir()
    assert len(emitted) == len(OUTPUTS)
    for name, source in zip(OUTPUTS, emitted):
        path = overlay / name
        compile(source, str(path), "exec")
        path.write_text(source)

    args = argv.copy()
    for i, (source, dest, mode) in volume_args.items():
        if dest.name in OUTPUTS:
            args[i] = ":".join((str(overlay / dest.name), str(dest), *mode))
        elif source.is_relative_to(reference):
            relocated = candidate / source.relative_to(reference)
            if source.is_dir():
                relocated.mkdir(parents=True, exist_ok=True)
            relocated.resolve(strict=True).relative_to(candidate)
            args[i] = ":".join((str(relocated), str(dest), *mode))
    name = "task18-sglang-cold128-tail-small-context-" + candidate.name.rsplit(".", 1)[-1]
    args[args.index("--name") + 1] = name
    label, = (i for i, value in enumerate(args) if value.startswith("task18.run="))
    args[label] = "task18.run=" + name
    image, = (i for i, value in enumerate(args) if value.startswith("sha256:") and len(value) == 71)
    args[image:image] = ["-e", SWITCH + "=1"]
    assert args[-1] == argv[-1]
    launcher = candidate / "launch.sh"
    launcher.write_text(shlex.join(args) + "\n")
    name_file = candidate / "name"
    name_file.write_text(name + "\n")
    review = candidate / "launch-review.json"
    doc = json.loads(review.read_bytes())
    doc["formal_launch_sha256"] = digest(launcher)
    review.write_text(json.dumps(doc, indent=2) + "\n")
    manifest = candidate / "inputs.sha256"
    entries = read_manifest(manifest)
    for path in (launcher, name_file, review, *overlay.iterdir()):
        entries[path.relative_to(candidate).as_posix()] = digest(path)
    manifest.write_text("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)))
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name],
                   cwd=candidate, check=True)
    return {
        "scope": "Selected cold 128K with native routed experts only at the 32-row SWA replay tail.",
        "control_accepted_sha256": ACCEPTED,
        "control_launch_sha256": PINS["launch.sh"], "launch_sha256": digest(launcher),
        "inputs_sha256": digest(manifest), "fixed_quality_sha256": PINS["fixed-answer-131072.json"],
        "hc_import_sha256": HC_SHARD_SHA, "tail_switch": SWITCH,
        "frozen_inputs": inputs, "compile_seed_files": seeds, "common_shape_cases": fixture_cases,
        "inherited_router_sha256": digest(candidate / ROUTER),
        "overlays": {p.name: digest(p) for p in sorted(overlay.iterdir())},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.reference.resolve(strict=True), args.candidate.resolve(strict=True)), indent=2))
