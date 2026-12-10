"""Bind the eager Q/KV overlap variant to the admitted cold-64K run."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from prepare_cold64_prefill_overlap import ENVIRONMENT, MODEL_SHA256, render
from stage_fuseep_batch_validation_formal import digest, immutable_inputs, read_manifest


PINS = {
    "launch.sh": "be3c1002031383767f63b8da396bbb1a574e0283abe0c471f6af75df4efb29e7",
    "inputs.sha256": "e2ed1942b666760c8ffde5da9202731d7eea12f6914aaefd0c7b629e5d2b394a",
    "fixed-answer-65536.json": "bb9176633469057326b36a2c46b16790c3808225294d70907121ad4a92b1c057",
}
MODEL_DEST = "/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py"
RUNNER = Path("selected-external/1-decode_cuda_graph_runner.py")
RUNNER_SHA = "cfc19d2f0e5b14263c4b1c78e3e092372fa61b34166b7de446a3a963cd45b501"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def stage(reference, candidate):
    assert (reference/"formal.exit").read_text().strip()=="0"
    assert all(digest(reference/name)==pin for name,pin in PINS.items())
    assert digest(reference/RUNNER)==RUNNER_SHA and not any(candidate.iterdir())
    original=shlex.split((reference/"launch.sh").read_text())
    assert "SGLANG_NPU_USE_MULTI_STREAM=1" in original
    assert not any(item.startswith(ENVIRONMENT+"=") for item in original)
    plan_key="SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan,=(Path(item.removeprefix(plan_key)).relative_to("/task") for item in original if item.startswith(plan_key))
    out=Path(json.loads((reference/"runtime"/plan).read_bytes())["output_dir"]).relative_to("/task")
    inputs,seeds=immutable_inputs(reference,candidate,original,out)
    (candidate/"runtime/baseline/sglang").mkdir(parents=True,exist_ok=True)
    (candidate/RUNNER).parent.mkdir(parents=True,exist_ok=True)
    copyfile(reference/RUNNER,candidate/RUNNER)

    overlay=candidate/"overlap-overlay"/"deepseek_v4.py"
    overlay.parent.mkdir()
    args=original.copy()
    name="task18-sglang-cold64-qkv-overlap-"+candidate.name.rsplit(".",1)[-1]
    args[args.index("--name")+1]=name
    label,=(i for i,item in enumerate(args) if item.startswith("task18.run="))
    args[label]="task18.run="+name
    declared_model_pins=[]
    for i,item in enumerate(original[1:],1):
        if original[i-1]!="-v":
            continue
        host,dest,*mode=item.split(":")
        source=Path(host)
        if dest==MODEL_DEST:
            assert mode==["ro"] and source.is_relative_to(reference)
            assert digest(source)==MODEL_SHA256
            overlay.write_text(render(source.read_bytes()))
            args[i]=":".join((str(overlay),dest,*mode))
            declared_model_pins.append(digest(overlay))
        elif source.is_relative_to(reference):
            copied=candidate/source.relative_to(reference)
            if source.is_dir():
                copied.mkdir(parents=True,exist_ok=True)
            copied.resolve(strict=True).relative_to(candidate)
            args[i]=":".join((str(copied),dest,*mode))
    model_pin,=declared_model_pins
    at=args.index(IMAGE)
    args[at:at]=["-e",ENVIRONMENT+"=1"]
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
    for p in (launcher,review,candidate/"name",overlay,candidate/RUNNER):
        entries[p.relative_to(candidate).as_posix()]=digest(p)
    manifest.write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))
    subprocess.run(["bash","-n",str(launcher)],check=True)
    subprocess.run(["sha256sum","--check","--strict","--quiet",manifest.name],check=True,cwd=candidate)
    return {"scope":"Cold64 selected control with Q/KV overlap source and one enabling environment variable.",
            "control_launch_sha256":PINS["launch.sh"],"candidate_launch_sha256":digest(launcher),
            "candidate_model_sha256":model_pin,"frozen_inputs":inputs,"compile_seed_files":seeds}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("candidate",type=Path)
    print(json.dumps(stage(**{k:v.resolve(strict=True) for k,v in vars(parser.parse_args()).items()}),indent=2))
