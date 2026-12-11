"""Stage the same-host narrow control at the exact KV cap of the wide candidate."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile

from assemble_local_query_peer_delta import restore
from prepare_samehost_compact_replication import prepare
from prepare_wide48_samehost_pair import ARCHIVE
from rebind_local_query_peer_pair import MODEL_INDEX, rebind
from stage_cold64_wide48 import FEATURE, NARROW, WIDE
from stage_wide48_headroom import CANDIDATE_CAP, digest, dump, replace_capacity


REFERENCE_RECEIPT = "848189de4a560626850e571ed06137fe8e3ccc6871ae647e4202f4c370278189"


def assert_arm_alignment(narrow, wide):
    left, right = (shlex.split((arm / "launch.sh").read_text()) for arm in (narrow, wide))
    assert FEATURE not in left and right.count(FEATURE) == 1
    assert left[-1].count(NARROW) == 1
    assert left[-1].replace(NARROW, WIDE, 1) == right[-1]


def stage(root, archive, datasets, model, wide_run):
    assert not any(root.iterdir())
    assert digest(archive) == ARCHIVE and digest(model / "quant_model_weights.safetensors.index.json") == MODEL_INDEX
    wide_binding = json.loads((wide_run / "fresh-wide48-pair.json").read_bytes())
    capacity = wide_binding["kv_capacity_experiment"]
    assert capacity["candidate_launch_token_cap"] == CANDIDATE_CAP
    assert wide_binding["narrow_accepted_sha256"] == REFERENCE_RECEIPT
    wide = (wide_run / wide_binding["wide_stage"]).resolve(strict=True)
    assert wide.is_relative_to(wide_run) and digest(wide / "launch.sh") == wide_binding["wide_launch_sha256"]
    old_control = (wide_run / wide_binding["narrow_stage"]).resolve(strict=True)
    assert digest(old_control / "launch.sh") == wide_binding["narrow_launch_sha256"]
    branch = Path(tempfile.mkdtemp(prefix="narrow.", dir=root))
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        assert all((branch / m.name).resolve().is_relative_to(branch) and (m.isdir() or m.isfile())
                   for m in members)
        bundle.extractall(branch, members)
    frozen = restore(branch, datasets)
    assert frozen == wide_binding["frozen_reference"]
    source = json.loads((branch / "pair-proofs.json").read_bytes())
    rebound = {name: rebind(branch / name, model, source[name]) for name in ("control", "candidate")}
    dump(branch / "peer-rebind.json", rebound)
    prepare(branch)
    narrow = branch / "candidate"
    launch = narrow / "launch.sh"
    review = narrow / "launch-review.json"
    launch_review = json.loads(review.read_bytes())
    assert digest(launch) == launch_review["formal_launch_sha256"]
    assert shlex.split(launch.read_text())[-1] == shlex.split((old_control / "launch.sh").read_text())[-1]
    launch.write_text(replace_capacity(launch.read_text()))
    assert_arm_alignment(narrow, wide)
    launch_review["formal_launch_sha256"] = digest(launch)
    dump(review, launch_review)
    manifest = narrow / "inputs.sha256"
    pins = {path.strip(): checksum for checksum, path in
            (row.split(maxsplit=1) for row in manifest.read_text().splitlines())}
    pins.update({p.name: digest(p) for p in (launch, review)})
    manifest.write_text("".join(f"{pins[key]}  {key}\n" for key in sorted(pins)))
    subprocess.run(["bash", "-n", launch.name], check=True, cwd=narrow)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", manifest.name], check=True, cwd=narrow)
    result = {"scope": "Same 910C host and same KV cap for cold 64K width comparison.",
              "kv_token_cap": CANDIDATE_CAP, "frozen_inputs": frozen,
              "narrow_stage": narrow.relative_to(root).as_posix(), "wide_stage": os.path.relpath(wide, root),
              "narrow_launch_sha256": digest(launch), "wide_launch_sha256": digest(wide / "launch.sh"),
              "narrow_input_manifest_sha256": digest(manifest), "wide_parent": os.path.relpath(wide_run, root)}
    dump(root / "fresh-wide48-pair.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "datasets", "model", "wide_run"):
        parser.add_argument(key, type=Path)
    paths = {key: value.resolve(strict=True) for key, value in vars(parser.parse_args()).items()}
    print(json.dumps(stage(**paths), indent=2))
