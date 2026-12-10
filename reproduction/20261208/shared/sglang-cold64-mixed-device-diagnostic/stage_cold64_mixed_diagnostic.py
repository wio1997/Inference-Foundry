"""Build the short-tier diagnostic from an accepted run and known observers."""

import argparse
import json
from pathlib import Path
from runpy import run_path
import shlex
from shutil import copyfile
import subprocess

from stage_fuseep_batch_validation_formal import digest, immutable_inputs, read_manifest


PIN = {
    "launch.sh":"be3c1002031383767f63b8da396bbb1a574e0283abe0c471f6af75df4efb29e7",
    "inputs.sha256":"e2ed1942b666760c8ffde5da9202731d7eea12f6914aaefd0c7b629e5d2b394a",
    "fixed-answer-65536.json":"bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057",
}
ORIGINAL_SCHEDULER = "1855767c1c11cf866a602a9241016f9952f059e1bada0f5f7d9de4d911018990"
GRAPH_RUNNER = Path("selected-external/1-decode_cuda_graph_runner.py")
GRAPH_RUNNER_SHA = "cfc19d2f0e5b14263c4b1c78e3e092372fa61b34166b7de446a3a963cd45b501"
OBSERVERS = {
    "scheduler.py":"f6d8f9105d002c662a3eed8f06f9d127cc7fb2ebf02b4178277a34ea8e5302f7",
    "sglang_scheduler_trace.py":"4d96ee5b8036660beeb6c046a1a9514e6bc6219ebd8fd0e19f5fd7a365e87221",
}
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"
BINDER_SHA = "8974123c1def3acc1c5b78fca0403c4e0a7abaaba57583432acc52a815d0a771"


def stage(reference, candidate, observers, original_binder, completion, target_path, profiler, *,
          pins=PIN, copy_inputs=immutable_inputs, require_external_runner=True,
          name_prefix="task18-sglang-cold64-mixed-trace"):
    assert (reference/"formal.exit").read_text().strip()=="0"
    assert all(digest(reference/name)==checksum for name,checksum in pins.items())
    assert all(digest(observers/name)==checksum for name,checksum in OBSERVERS.items())
    assert digest(original_binder)==BINDER_SHA and not any(candidate.iterdir())
    original=shlex.split((reference/"launch.sh").read_text())
    flag="SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan,=(Path(arg.removeprefix(flag)).relative_to("/task") for arg in original if arg.startswith(flag))
    output=Path(json.loads((reference/"runtime"/plan).read_bytes())["output_dir"]).relative_to("/task")
    inputs,seeds=copy_inputs(reference,candidate,original,output)
    # This read-only runner is frozen by the selected launch overlay, which
    # was added after the original transport inventory.
    external=reference/GRAPH_RUNNER
    pinned_external = []
    if require_external_runner or external.exists():
        assert digest(external)==GRAPH_RUNNER_SHA
        (candidate/GRAPH_RUNNER).parent.mkdir(parents=True,exist_ok=True)
        copyfile(external,candidate/GRAPH_RUNNER)
        pinned_external.append(candidate/GRAPH_RUNNER)
    (candidate/"runtime/baseline/sglang").mkdir(parents=True,exist_ok=True)
    (candidate/"runtime/request-trace").mkdir()
    overlay=candidate/"trace-overlay"
    overlay.mkdir()
    for name in OBSERVERS:
        copyfile(observers/name,overlay/name)
    copyfile(profiler,overlay/profiler.name)

    target=json.loads(target_path.read_bytes())
    rid=target["target_request_id"]
    run_args=original.copy()
    name=name_prefix+"-"+candidate.name.rsplit(".",1)[-1]
    run_args[run_args.index("--name")+1]=name
    label,=(i for i,v in enumerate(run_args) if v.startswith("task18.run="))
    run_args[label]="task18.run="+name
    scheduler_mounts=0
    for i,arg in enumerate(original[1:],1):
        if arg.endswith("/managers/scheduler.py:ro") and original[i-1]=="-v":
            host,dest,mode=arg.split(":")
            assert digest(Path(host))==ORIGINAL_SCHEDULER
            run_args[i]=f"{overlay/'scheduler.py'}:{dest}:{mode}"
            scheduler_mounts+=1
        elif original[i-1]=="-v":
            host,dest,*mode=arg.split(":")
            source=Path(host)
            if source.is_relative_to(reference):
                relocated=candidate/source.relative_to(reference)
                if source.is_dir():
                    relocated.mkdir(parents=True,exist_ok=True)
                relocated.resolve(strict=True).relative_to(candidate)
                run_args[i]=":".join((str(relocated),dest,*mode))
    assert scheduler_mounts==1
    position=run_args.index(IMAGE)
    run_args[position:position]=[
        "-v",f"{overlay/'sglang_scheduler_trace.py'}:/sgl-workspace/sglang/python/sglang_scheduler_trace.py:ro",
        "-v",f"{overlay/profiler.name}:/sgl-workspace/sglang/python/{profiler.name}:ro",
        "-e",f"SGLANG_REQUEST_TRACE_RID={rid}",
        "-e","SGLANG_REQUEST_TRACE_DIR=/task/request-trace",
        "-e","SGLANG_TASK18_PROFILE_FOLLOWING=1",
    ]
    assert run_args[-1]==original[-1]
    (candidate/"name").write_text(name+"\n")
    launcher=candidate/"launch.sh"
    launcher.write_text(shlex.join(run_args)+"\n")
    review=candidate/"launch-review.json"
    details=json.loads(review.read_bytes())
    details["formal_launch_sha256"]=digest(launcher)
    review.write_text(json.dumps(details,indent=2)+"\n")
    manifest=candidate/"inputs.sha256"
    entries=read_manifest(manifest)
    for path in [candidate/"name",launcher,review,*pinned_external,*sorted(overlay.iterdir())]:
        entries[path.relative_to(candidate).as_posix()]=digest(path)
    manifest.write_text("".join(f"{entries[p]}  {p}\n" for p in sorted(entries)))

    # Reuse the already checked OpenAI binder, generalizing only its fixture profile.
    text=original_binder.read_text()
    guard='if phase["input_tokens"] != 32768:'
    assert text.count(guard)==1
    adapted=overlay/"bind_trace_rid.py"
    adapted.write_text(text.replace(guard,'if phase["input_tokens"] != target["input_tokens"]:',1))
    accepted,=(reference/"runtime/results/sglang").glob("*/accepted_phases.json")
    result=run_path(str(adapted))["bind"](candidate,completion,accepted,target_path)
    (candidate/"rid-binding.json").write_text(json.dumps(result,indent=2)+"\n")
    subprocess.run(["sha256sum","--check","--strict","--quiet",manifest.name],check=True,cwd=candidate)
    subprocess.run(["bash","-n",str(launcher)],check=True)
    return {"scope":"Timing and device diagnostic only. The model, request inputs, placement and serving arguments equal the reference.",
            "reference_launch_sha256":pins["launch.sh"],"candidate_launch_sha256":digest(launcher),
            "frozen_inputs_copied":inputs,"compile_seed_files":seeds,"profiler_sha256":digest(profiler),
            "rid_binding":result}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","candidate","observers","original_binder","completion","target_path","profiler"):
        parser.add_argument(name,type=Path)
    print(json.dumps(stage(**{k:v.resolve(strict=True) for k,v in vars(parser.parse_args()).items()}),indent=2))
