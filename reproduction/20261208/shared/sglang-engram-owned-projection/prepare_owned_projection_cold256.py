"""Stage a same-host long-context pair from the qualified unseeded launch assets."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
from shutil import copy2, copytree
import subprocess
import tarfile
import tempfile

from render_owned_projection import GATE_SHA, NATIVE_SHA, gate, native, render


PAYLOAD = "e4473c448c2959647c77be79e494f9b65916588a37b50662489f3fa0e7375247"
SUPPORT = "65ec0e5faf83ed6b67393b77342be204dd472a15371885b5a89e8d1e0d7f2d28"
QUALIFIED = "625fa6bd43540cff9153e0882fae3fbd766d5be287299b97adfa77e05d304c70"
SOURCE_LAUNCH = "7267c3b4b8db1c9aad6e773088798b6adbe5d986a3fb3219980be4657e67fd92"
GATE_RENDERED = "34d44ae032dbfc8f2091530e1c59f1244068c42c98a3aad4d6bfd455fa2e70f8"
FLAG = "SGLANG_NPU_ENGRAM_REUSE_PROJECTION"
PATHS = {"runtime/compat/runtime/g33/engram_npu_uva.py": (GATE_SHA, gate),
         "runtime/compat/runtime/g31/engram.py": (NATIVE_SHA, native)}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def unpack(source, stage):
    with tarfile.open(source, "r:gz") as package:
        members = package.getmembers()
        assert all((stage / member.name).resolve().is_relative_to(stage) and (member.isfile() or member.isdir())
                   for member in members)
        package.extractall(stage, members)


def verify_launch(stage, baseline, mode):
    launch = stage / "launch.sh"
    review_file = stage / "launch-review.json"
    review = json.loads(review_file.read_bytes())
    assert review["formal_launch_sha256"] == digest(launch)
    words = shlex.split(launch.read_text())
    args = shlex.split(words[-1])
    for option, expected in (("--prefill-decode-interval", "1"), ("--chunked-prefill-size", "32768"),
                             ("--max-total-tokens", "1100000"), ("--max-running-requests", "16")):
        assert args[args.index(option) + 1] == expected
    assert not any(part.startswith(FLAG + "=") for part in words)
    assert "SGLANG_NPU_ENGRAM_GATE_CHUNK_ROWS=1024" in words
    tag = words.index("--entrypoint")
    words[tag:tag] = ["-e", f"{FLAG}={mode}"]
    launch.write_text(shlex.join(words) + "\n")
    review["formal_launch_sha256"] = digest(launch)
    review_file.write_text(json.dumps(review, indent=2) + "\n")
    names = baseline + list(PATHS)
    (stage / "inputs.sha256").write_text("".join(f"{digest(stage / name)}  {name}\n" for name in sorted(names)))
    subprocess.run(["bash", "-n", "launch.sh"], cwd=stage, check=True)
    subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "inputs.sha256"], cwd=stage, check=True)
    container = (stage / "name").read_text().strip()
    normalized = [part.replace(str(stage), "<stage>").replace(container, "<container>") for part in words]
    return normalized, review


def stage(root, historical, reference):
    assert not any(root.iterdir())
    assert (reference / "formal.exit").read_text().strip() == "0"
    assert digest(reference / "launch.sh") == SOURCE_LAUNCH
    receipt, = reference.glob("runtime/results/sglang/*/accepted_phases.json")
    assert digest(receipt) == QUALIFIED
    payload, support_bundle = (historical / name for name in ("payload.tar.gz", "support.tar.gz"))
    assert digest(payload) == PAYLOAD and digest(support_bundle) == SUPPORT
    support = root / "support"
    support.mkdir()
    unpack(support_bundle, support)
    baseline = [line.split(maxsplit=1)[1].strip() for line in (support / "inputs.sha256").read_text().splitlines()]
    copy2(support / "independent-sqlite.R5CPCz/export_sglang_receipt.py", root / "export_sglang_receipt.py")
    roles = {}
    manifests = []
    paths = {}
    for role, mode in (("control", 0), ("candidate", 1)):
        arm = Path(tempfile.mkdtemp(prefix=role + ".", dir=root))
        unpack(payload, arm)
        subprocess.run(["sha256sum", "--check", "--strict", "--quiet", "transfer-files.sha256"], cwd=arm, check=True)
        subprocess.run(["python3", "-B", "relocate_sglang_bounded_replay.py", "rebind", str(arm)], cwd=arm,
                       check=True, stdout=subprocess.DEVNULL)
        for name in ("peer-support", "smoke-reference"):
            copytree(support / name, arm / name, dirs_exist_ok=True)
        copy2(support / "run_sglang_a3_tail_formal.sh", arm)
        for file, (pin, transform) in PATHS.items():
            path = arm / file
            assert not path.is_symlink() and path.resolve().is_relative_to(arm)
            render(path, path, pin, transform)
        assert digest(arm / next(iter(PATHS))) == GATE_RENDERED
        args, review = verify_launch(arm, baseline, mode)
        hashes = {file: digest(arm / file) for file in PATHS}
        roles[role] = {"directory": arm.name, "launch_sha256": review["formal_launch_sha256"],
                       "manifest_sha256": digest(arm / "inputs.sha256"), "engram_source_sha256": hashes}
        paths[role] = args
        manifests.append(tuple(review[key] for key in ("baseline_launch_sha256", "input_manifest_sha256",
                                                        "measured_source_manifest_sha256")))
    assert manifests[0] == manifests[1]
    historic_args = shlex.split((reference / "launch.sh").read_text())[-1]
    assert paths["control"][-1] == historic_args
    a, b = paths.values()
    assert len(a) == len(b) and [(x, y) for x, y in zip(a, b) if x != y] == [(f"{FLAG}=0", f"{FLAG}=1")]
    assert roles["control"]["engram_source_sha256"] == roles["candidate"]["engram_source_sha256"]
    result = {"cold_input_tokens": 262144, "kv_token_cap": 1100000, "feature_flag": FLAG, "arms": roles,
              "reference_accepted_sha256": QUALIFIED, "frozen_sha256": list(manifests[0])}
    (root / "engram-cold256-pair.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "historical", "reference"):
        parser.add_argument(key, type=Path)
    print(json.dumps(stage(**{key: path.resolve(strict=True) for key, path in vars(parser.parse_args()).items()}),
                     indent=2))
