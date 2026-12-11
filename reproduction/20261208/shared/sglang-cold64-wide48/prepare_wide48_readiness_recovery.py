"""Recreate the 48K arm after its own readiness checker rejected the intended width."""

import argparse
import json
import os
from pathlib import Path
import shlex
import tarfile
import tempfile

from assemble_local_query_peer_delta import restore
from prepare_samehost_compact_replication import prepare
from prepare_wide48_samehost_pair import ARCHIVE, REFERENCE_LAUNCH
from rebind_local_query_peer_pair import MODEL_INDEX, rebind
from stage_cold64_wide48 import NARROW, WIDE, compact, stage


REJECTED_READY = "AssertionError: ('chunked_prefill_size', 8192, 12288)"


def recover(previous, output, archive, data, model, reference):
    assert not any(output.iterdir())
    assert output.parent == previous
    assert (previous / "pair.exit").read_text().strip() == "1"
    description = json.loads((previous / "fresh-wide48-pair.json").read_bytes())
    control, old = ((previous / description[f"{role}_stage"]).resolve(strict=True) for role in ("narrow","wide"))
    assert control.is_relative_to(previous) and old.is_relative_to(previous)
    assert (control / "formal.exit").read_text().strip() == "0"
    assert (old / "formal.exit").read_text().strip() == "1" and REJECTED_READY in (old / "pair-controller.log").read_text()
    assert compact.digest(control / "launch.sh") == description["narrow_launch_sha256"]
    assert compact.digest(archive) == ARCHIVE and compact.digest(reference / "launch.sh") == REFERENCE_LAUNCH
    assert compact.digest(model / "quant_model_weights.safetensors.index.json") == MODEL_INDEX
    new = Path(tempfile.mkdtemp(prefix="wide.", dir=output))
    with tarfile.open(archive, "r:gz") as src:
        members = src.getmembers()
        assert all((new / item.name).resolve().is_relative_to(new) and (item.isdir() or item.isfile()) for item in members)
        src.extractall(new,members)
    verified = restore(new,data)
    before = json.loads((new / "pair-proofs.json").read_bytes())
    rebound = {name:rebind(new/name,model,before[name]) for name in ("control","candidate")}
    (new / "peer-rebind.json").write_text(json.dumps(rebound,indent=2)+"\n")
    prepare(new)
    proof = stage(new,reference)
    baseline,args = (shlex.split((path / "launch.sh").read_text())[-1] for path in (control,new/"candidate"))
    assert baseline.replace(NARROW,WIDE,1)==args
    receipt, = control.glob("runtime/results/sglang/*/accepted_phases.json")
    result = {"scope":"A recovered wide arm with the successful fresh same-host narrow arm.",
              "narrow_stage":os.path.relpath(control,output),"wide_stage":f"{new.name}/candidate",
              "narrow_launch_sha256":description["narrow_launch_sha256"],"narrow_accepted_sha256":compact.digest(receipt),
              "wide_launch_sha256":proof["formal_launch_sha256"],"wide_sources":proof["rendered_sources"],
              "readiness_check_sha256":proof["readiness_check_sha256"],"expected_effective_chunk_tokens":12288,
              "frozen_reference":verified}
    (output / "fresh-wide48-pair.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("previous","output","archive","data","model","reference"):
        p.add_argument(name,type=Path)
    print(json.dumps(recover(**{key:value.resolve(strict=True) for key,value in vars(p.parse_args()).items()}),indent=2))
