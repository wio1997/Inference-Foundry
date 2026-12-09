"""Clone the measured spare-node control with two reviewed source changes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

from prepare_fuseep_batch_validation import MODEL_SHA, WRAPPER_SHA, bind

TARGETS = {
    "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py": MODEL_SHA,
    "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py": WRAPPER_SHA,
}
EXCLUDE = (
    "/runtime/results/", "/runtime/client-tmp/", "/runtime/baseline/sglang/server.log",
    "/runtime/refill_route_audit.jsonl", "/runtime/refill_completion_publication.jsonl",
    "/formal.*", "/fixed-answer-*.json", "/ready.json", "/health.txt",
    "/aisbench.log", "/aisbench.lock", "/aisbench-command-plan.json",
    "/docker.log", "/npu-before.txt", "/provider-mapped.json",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage(control, new):
    review = json.loads((control / "launch-review.json").read_text())
    old = (control / "launch.sh").read_bytes()
    if digest(control / "launch.sh") != review["formal_launch_sha256"]:
        raise ValueError("Control launcher differs from its retained receipt")
    if any(new.iterdir()) and (not (new / "launch.sh").is_file()
                              or (new / "launch.sh").read_bytes() != old
                              or (new / "formal.phase").exists()):
        raise ValueError("Candidate requires a fresh or untouched clone")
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
    audit_output = f"/runtime/{output.as_posix()}/"
    excludes = [f"--exclude={name}" for name in (*EXCLUDE, audit_output)]
    subprocess.run(["rsync", "-a", *excludes, f"{control}/", f"{new}/"], check=True)

    locators = {}
    for i in range(1, len(launch)):
        if launch[i - 1] != "-v":
            continue
        host, inside, *flags = launch[i].split(":")
        source = Path(host)
        if source.is_relative_to(control):
            relocated = new / source.relative_to(control)
            relocated.resolve(strict=True).relative_to(new)
            if inside in TARGETS:
                if flags != ["ro"] or digest(relocated) != TARGETS[inside] or inside in locators:
                    raise ValueError(f"Unexpected mounted control source for {inside}")
                locators[inside] = relocated
            launch[i] = ":".join([str(relocated), inside, *flags])
        elif inside in TARGETS:
            raise ValueError(f"The candidate cannot replace an external mount: {inside}")

    wrapper, model = (locators[k] for k in reversed(TARGETS))
    recorded = []
    for source, changed in zip((wrapper, model), bind(wrapper.read_text(), model.read_text())):
        base = digest(source)
        compile(changed, source.name, "exec")
        if source.is_symlink():
            raise ValueError("Refusing to overwrite a linked runtime source")
        source.write_text(changed)
        recorded.append({"path":source.relative_to(new).as_posix(), "base":base, "candidate":digest(source)})

    name = f"task18-sglang-batch-route-{new.name.rsplit('.', 1)[-1]}"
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
        "cleared_audit_output":audit_output,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.control.resolve(strict=True), args.output.resolve(strict=True))
