"""Stage the pinned cold32 baseline with its independent tail-only context."""

import argparse
import json
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess

from prepare_cold32_swa_tail_small_context import FUSEEP_SHA, MODEL_SHA, ROUTED_SHA, STARTUP_SHA, SWITCH
from stage_fuseep_batch_validation_formal import digest, immutable_inputs, read_manifest


PINS={
    "launch.sh":"48439cbaf2b2d3cca77d53a824f0368ec7a767473d1095172142c549c62b44d6",
    "inputs.sha256":"13db06bad00ebed6516f4cf8f2e5a11336bcccfd0f06eb1bd139985ca7a6c95c",
    "fixed-answer-32768.json":"2b9651c460013c3a52e0a506dec34af00fa8e11891fb88c126c120179517d7f5",
}
SOURCE={
    "deepseek_v4.py":MODEL_SHA,"fuseep_dsv41.py":FUSEEP_SHA,
    "sglang_mega_moe_routed.py":ROUTED_SHA,"a3_fuseep_startup.py":STARTUP_SHA,
}
IMAGE="sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def stage(reference,candidate,rendered,proof_path):
    assert (reference/"formal.exit").read_text().strip()=="0"
    assert all(digest(reference/name)==pin for name,pin in PINS.items())
    proof=json.loads(proof_path.read_bytes())
    pins=proof["output_sha256"]
    assert pins.keys()==SOURCE.keys() and all(digest(rendered/name)==pin for name,pin in pins.items())
    assert proof["max_rows_requested_for_tail_context"]==32 and not any(candidate.iterdir())
    original=shlex.split((reference/"launch.sh").read_text())
    assert "SGLANG_DSV41_ROUTED_MEGA_MOE=0" in original
    assert not any(arg.startswith(SWITCH+"=") for arg in original)
    plan_key="SGLANG_G95_MAPPING_AUDIT_PLAN="
    plan,=(Path(item.removeprefix(plan_key)).relative_to("/task") for item in original if item.startswith(plan_key))
    out=Path(json.loads((reference/"runtime"/plan).read_bytes())["output_dir"]).relative_to("/task")
    inputs,seeds=immutable_inputs(reference,candidate,original,out)
    (candidate/"runtime/baseline/sglang").mkdir(parents=True,exist_ok=True)
    overlay=candidate/"swa-tail-overlay"
    overlay.mkdir()
    for name in SOURCE:
        copyfile(rendered/name,overlay/name)

    args=original.copy()
    name="task18-sglang-cold32-tail-small-context-"+candidate.name.rsplit(".",1)[-1]
    args[args.index("--name")+1]=name
    label,=(i for i,item in enumerate(args) if item.startswith("task18.run="))
    args[label]="task18.run="+name
    found=set()
    for i,item in enumerate(original[1:],1):
        if original[i-1]!="-v":
            continue
        host,dest,*mode=item.split(":")
        source=Path(host)
        basename=Path(dest).name
        if basename in SOURCE:
            assert source.is_relative_to(reference) and mode==["ro"] and basename not in found
            assert digest(source)==SOURCE[basename]
            args[i]=":".join((str(overlay/basename),dest,*mode))
            found.add(basename)
        elif source.is_relative_to(reference):
            copied=candidate/source.relative_to(reference)
            if source.is_dir():
                copied.mkdir(parents=True,exist_ok=True)
            copied.resolve(strict=True).relative_to(candidate)
            args[i]=":".join((str(copied),dest,*mode))
    assert found==SOURCE.keys()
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
    for p in (launcher,review,candidate/"name",*overlay.iterdir()):
        entries[p.relative_to(candidate).as_posix()]=digest(p)
    manifest.write_text("".join(f"{entries[k]}  {k}\n" for k in sorted(entries)))
    subprocess.run(["bash","-n",str(launcher)],check=True)
    subprocess.run(["sha256sum","--check","--strict","--quiet",manifest.name],check=True,cwd=candidate)
    return {"scope":"Cold32 admitted control with only the small context and replay tail route enabled.",
            "control_launch_sha256":PINS["launch.sh"],"candidate_launch_sha256":digest(launcher),
            "overlay_sha256":pins,"frozen_inputs":inputs,"compile_seed_files":seeds}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","candidate","rendered","proof_path"):
        parser.add_argument(name,type=Path)
    print(json.dumps(stage(**{k:v.resolve(strict=True) for k,v in vars(parser.parse_args()).items()}),indent=2))
