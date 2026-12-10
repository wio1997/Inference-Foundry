"""Bind replay-tail-only native MegaMoE to the admitted cold-64K run."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from prepare_cold64_swa_tail_native_moe import FUSEEP_SHA, MODEL_SHA, SWITCH, render
from stage_fuseep_batch_validation_formal import digest, immutable_inputs, read_manifest


PINS = {
    "launch.sh": "be3c1002031383767f63b8da396bbb1a574e0283abe0c471f6af75df4efb29e7",
    "inputs.sha256": "e2ed1942b666760c8ffde5da9202731d7eea12f6914aaefd0c7b629e5d2b394a",
    "fixed-answer-65536.json": "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057",
}
MODEL_DEST = "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py"
FUSEEP_DEST = "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/fuseep_dsv41.py"
RUNNER = Path("selected-external/1-decode_cuda_graph_runner.py")
RUNNER_SHA = "cfc19d2f0e5b14263c4b1c78e3e092372fa61b34166b7de446a3a963cd45b501"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def stage(reference, candidate):
    assert (reference/"formal.exit").read_text().strip()=="0"
    assert all(digest(reference/name)==pin for name,pin in PINS.items())
    assert digest(reference/RUNNER)==RUNNER_SHA and not any(candidate.iterdir())
    original=shlex.split((reference/"launch.sh").read_text())
    assert "SGLANG_DSV41_ROUTED_MEGA_MOE=1" in original and "SGLANG_DSV41_ROUTED_MEGA_MOE_GRAPH_ONLY=1" in original
    assert not any(item.startswith(SWITCH+"=") for item in original)
    plan_key="SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan,=(Path(item.removeprefix(plan_key)).relative_to("/task") for item in original if item.startswith(plan_key))
    out=Path(json.loads((reference/"runtime"/plan).read_bytes())["output_dir"]).relative_to("/task")
    inputs,seeds=immutable_inputs(reference,candidate,original,out)
    (candidate/"runtime/baseline/sglang").mkdir(parents=True,exist_ok=True)
    (candidate/RUNNER).parent.mkdir(parents=True,exist_ok=True)
    copyfile(reference/RUNNER,candidate/RUNNER)

    overlay=candidate/"swa-tail-overlay"
    overlay.mkdir()
    source_mounts={}
    for i, item in enumerate(original[1:],1):
        if original[i-1]!="-v":
            continue
        host,dest,*mode=item.split(":")
        if dest in (MODEL_DEST,FUSEEP_DEST):
            assert mode==["ro"] and Path(host).is_relative_to(reference)
            assert dest not in source_mounts
            source_mounts[dest]=Path(host)
    assert len(source_mounts)==2
    model,wrapper=render(source_mounts[MODEL_DEST].read_bytes(),source_mounts[FUSEEP_DEST].read_bytes())
    assert digest(source_mounts[MODEL_DEST])==MODEL_SHA and digest(source_mounts[FUSEEP_DEST])==FUSEEP_SHA
    patched={MODEL_DEST:overlay/"deepseek_v4.py",FUSEEP_DEST:overlay/"fuseep_dsv41.py"}
    for dest,contents in zip((MODEL_DEST,FUSEEP_DEST),(model,wrapper)):
        compile(contents,str(patched[dest]),"exec")
        patched[dest].write_text(contents)

    args=original.copy()
    name="task18-sglang-cold64-swa-tail-native-"+candidate.name.rsplit(".",1)[-1]
    args[args.index("--name")+1]=name
    label,=(i for i,item in enumerate(args) if item.startswith("task18.run="))
    args[label]="task18.run="+name
    for i,item in enumerate(original[1:],1):
        if original[i-1]!="-v":
            continue
        host,dest,*mode=item.split(":")
        source=Path(host)
        if dest in patched:
            args[i]=":".join((str(patched[dest]),dest,*mode))
        elif source.is_relative_to(reference):
            copied=candidate/source.relative_to(reference)
            if source.is_dir():
                copied.mkdir(parents=True,exist_ok=True)
            copied.resolve(strict=True).relative_to(candidate)
            args[i]=":".join((str(copied),dest,*mode))
    at=args.index(IMAGE)
    args[at:at]=["-e",SWITCH+"=1"]
    assert args[-1]==original[-1]
    launcher=candidate/"launch.sh"
    launcher.write_text(shlex.join(args)+"\n")
    (candidate/"name").write_text(name+"\n")
    review=candidate/"launch-review.json"
    content=json.loads(review.read_bytes())
    content["formal_launch_sha256"]=digest(launcher)
    review.write_text(json.dumps(content,indent=2)+"\n")
    manifest=candidate/"inputs.sha256"
    entries=read_manifest(manifest)
    for p in (launcher,review,candidate/"name",*patched.values(),candidate/RUNNER):
        entries[p.relative_to(candidate).as_posix()]=digest(p)
    manifest.write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))
    subprocess.run(["bash","-n",str(launcher)],check=True)
    subprocess.run(["sha256sum","--check","--strict","--quiet",manifest.name],check=True,cwd=candidate)
    return {"scope":"Admitted cold64 control with only eager replay-tail route selection and marking changed.",
            "control_launch_sha256":PINS["launch.sh"],"candidate_launch_sha256":digest(launcher),
            "candidate_model_sha256":digest(patched[MODEL_DEST]),"candidate_fuseep_sha256":digest(patched[FUSEEP_DEST]),"frozen_inputs":inputs,"compile_seed_files":seeds}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("candidate",type=Path)
    print(json.dumps(stage(**{k:v.resolve(strict=True) for k,v in vars(parser.parse_args()).items()}),indent=2))
