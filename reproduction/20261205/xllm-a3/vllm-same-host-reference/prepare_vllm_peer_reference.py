"""Restage the verified four-proposal vLLM reference on an isolated host."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import shutil


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def prepare(original, target, startup_fault_traces=False, donor_root=None, model_root=None):
    earlier = original / "foundry-runs/spec4"
    donor_runtime = (donor_root or original) / "foundry-runs/spec4/runtime"
    review = json.loads((original / "preflight.json").read_bytes())
    measured = original / "launch-four-proposals.sh"
    if digest(measured) != review["candidate_launch_sha256"] or review["candidate_num_speculative_tokens"] != 4:
        raise ValueError("The retained four-proposal launcher does not match its receipt")
    if (original / "reference.exit").read_text().strip() != "0":
        raise ValueError("Expected a completed four-proposal reference")
    entries = []
    for line in (original / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        relative = Path(relative.lstrip("*"))
        if relative.is_absolute() or ".." in relative.parts or digest(original / relative) != expected:
            raise ValueError(f"Verified vLLM preimage changed: {relative}")
        entries.append(relative)
    for relative in entries:
        old_file = original / relative
        new_file = target / relative
        new_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old_file, new_file)

    restaged = target / "foundry-runs/spec4"
    def exclude(directory, names):
        rel = Path(directory).relative_to(earlier)
        if rel == Path("runtime"):
            return {"results", "client-tmp"} & set(names)
        if rel == Path("runtime/baseline/vllm"):
            return {"server.log"} & set(names)
        if rel == Path("runtime/vllm_native134/tmp"):
            return set(names)
        return set()
    shutil.copytree(earlier, restaged, symlinks=True, ignore=exclude)
    prepared = json.loads((restaged / "prepared.json").read_bytes())
    if Path(prepared["runtimes"]["vllm"]) != donor_runtime:
        raise ValueError("Unexpected original benchmark root")
    runtime = restaged / "runtime"
    prepared["runtimes"]["vllm"] = str(runtime)
    (restaged / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\n")
    recipe = (original / "foundry-reference-verified").resolve(strict=True)
    (target / "foundry-reference-verified").symlink_to(recipe, target_is_directory=True)

    argv = shlex.split(measured.read_text())
    pos, = (i for i, value in enumerate(argv) if i and argv[i - 1] == "-v" and value == f"{donor_runtime}:/task")
    command = argv[-1]
    name = f"task18-vllm-spec4-peer-{target.name.rsplit('.', 1)[-1]}"
    argv[pos] = f"{runtime}:/task"
    argv[argv.index("--name") + 1] = name
    if model_root is not None:
        model_root = model_root.resolve(strict=True)
        model_position, = (
            i for i, value in enumerate(argv)
            if i and argv[i - 1] == "-v" and value.endswith(":/model:ro")
        )
        expected_hashes = json.loads((runtime / "datasets/manifest.json").read_bytes())["tokenizer_hashes"]
        if any(digest(model_root / relative) != expected for relative, expected in expected_hashes.items()):
            raise ValueError("The replacement model has different frozen controls")
        state_path = runtime / "assets-state.json"
        state = json.loads(state_path.read_bytes())
        donor_model = argv[model_position].removesuffix(":/model:ro")
        if state["phase"] != "assets_prepared" or Path(state["model"]) != Path(donor_model):
            raise ValueError("The prepared model differs from the donor's verified mount")
        state["model"] = str(model_root)
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        argv[model_position] = f"{model_root}:/model:ro"
    if startup_fault_traces:
        entry = argv.index("--entrypoint")
        argv[entry:entry] = ["-e", "PYTHONFAULTHANDLER=1", "-e", "TORCH_SHOW_CPP_STACKTRACES=1"]
    if argv[-1] != command:
        raise ValueError("vLLM serving options changed")
    launch = target / measured.name
    launch.write_text(shlex.join(argv) + "\n")
    review["candidate_container_name"] = name
    review["candidate_launch_sha256"] = digest(launch)
    review["runtime_launched"] = False
    (target / "preflight.json").write_text(json.dumps(review, indent=2) + "\n")
    manifest = (runtime / "datasets/manifest.json").read_bytes()
    print(json.dumps({
        "candidate_launch_sha256": review["candidate_launch_sha256"],
        "serving_flags_sha256": sha256(command.encode()).hexdigest(),
        "input_manifest_sha256": sha256(manifest).hexdigest(),
        "source_candidate_num_speculative_tokens": review["candidate_num_speculative_tokens"],
        "verified_original_files": len(entries),
        "startup_fault_traces": startup_fault_traces,
    }, indent=2))
    with (target / "SHA256SUMS").open("x") as out:
        for relative in entries:
            out.write(f"{digest(target / relative)}  {relative}\n")
    (target / "preflight.exit").write_text("0\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("--startup-fault-traces", action="store_true")
    cli.add_argument("--donor-root", type=Path)
    cli.add_argument("--model-root", type=Path)
    args = cli.parse_args()
    prepare(args.original.resolve(strict=True), args.target.resolve(strict=True),
            args.startup_fault_traces, args.donor_root, args.model_root)
