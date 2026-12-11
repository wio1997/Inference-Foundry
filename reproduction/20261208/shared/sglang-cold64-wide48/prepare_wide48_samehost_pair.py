"""Restore a fresh active 32K/48K chunk pair on a replacement 910C host."""

import argparse
import json
from pathlib import Path
import shlex
import tarfile
import tempfile

from assemble_local_query_peer_delta import restore
from prepare_samehost_compact_replication import prepare
from rebind_local_query_peer_pair import MODEL_INDEX, rebind
from stage_cold64_wide48 import NARROW, WIDE, compact, stage


ARCHIVE = "258f42735d25e34373ba7109fb7801f8ccb9a9a9551e77a66f04470227f67c81"
REFERENCE_LAUNCH = "0a32c76102078a0db1e67cf1547ae36f779014da683c894ab8709b74234bbd40"


def prepare_pair(archive, root, datasets, model, reference):
    assert compact.digest(archive) == ARCHIVE
    assert compact.digest(reference / "launch.sh") == REFERENCE_LAUNCH
    assert compact.digest(model / "quant_model_weights.safetensors.index.json") == MODEL_INDEX
    assert not (root / "fresh-wide48-pair.json").exists()
    stages, proof, frozen = {}, {}, {}
    for role in ("narrow", "wide"):
        arm = Path(tempfile.mkdtemp(prefix=role + ".", dir=root))
        with tarfile.open(archive, "r:gz") as bundle:
            items = bundle.getmembers()
            assert all((arm / m.name).resolve().is_relative_to(arm) and (m.isdir() or m.isfile()) for m in items)
            bundle.extractall(arm, items)
        frozen[role] = restore(arm, datasets)
        source = json.loads((arm / "pair-proofs.json").read_bytes())
        rebound = {name:rebind(arm / name, model, source[name]) for name in ("control", "candidate")}
        (arm / "peer-rebind.json").write_text(json.dumps(rebound,indent=2)+"\n")
        prepare(arm)
        if role == "wide":
            proof = stage(arm, reference)
        stages[role] = arm / "candidate"
    narrow, wide = (shlex.split((stages[name] / "launch.sh").read_text())[-1] for name in ("narrow", "wide"))
    assert narrow.replace(NARROW, WIDE, 1) == wide
    result = {
        "scope":"Fresh same-host active 32K chunk control and 48K chunk candidate.",
        "narrow_stage": stages["narrow"].relative_to(root).as_posix(),
        "wide_stage": stages["wide"].relative_to(root).as_posix(),
        "narrow_launch_sha256":compact.digest(stages["narrow"] / "launch.sh"),
        "wide_launch_sha256":proof["formal_launch_sha256"],
        "frozen_inputs":frozen,
        "wide_sources":proof["rendered_sources"],
    }
    (root / "fresh-wide48-pair.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","root","datasets","model","reference"):
        p.add_argument(name,type=Path)
    print(json.dumps(prepare_pair(**{key:path.resolve(strict=True) for key,path in vars(p.parse_args()).items()}),indent=2))
