"""Seal compiler artifacts from a terminated xLLM run for a fresh cold process."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

from stage_triton_warmup_seed import SUFFIXES, runtime_identity, safe_artifact


IMAGE = "sha256:344fde946796c9099acc1723b0457baa60a1df8de31b649fa0f283f40972d06c"
MODEL = "95c142f921a30bc4d048382cef21bb4faaeea0ee16efa83859d3dff762cf43c3"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(run, runtime, target):
    scope = json.loads((run / "aisbench/measurement_scope.json").read_bytes())
    identity = runtime_identity(runtime, IMAGE, "int8")
    if scope["image_id"] != IMAGE or (run / "build.sha256").read_text().split()[0] != identity["engine_sha256"]:
        raise ValueError("The compiler cache source used a different image or executable")
    if (run / "mega-moe-eager-overlay.sha256").read_text().strip() != MODEL:
        raise ValueError("The source was not the measured 256-row MegaMoE model")
    warm = run / "aisbench/warmup_131072_validated.json"
    formal = run / "aisbench/formal_131072_validated.json"
    first = run / "aisbench/compile_flagged_attempts/formal_131072_try1/formal_131072_validated.json"
    for path, count in ((warm, 16), (formal, 32), (first, 32)):
        v = json.loads(path.read_bytes())["request"]
        if (v["successful"], v["input_tokens"], v["output_tokens"]) != (count, 131072, 1024):
            raise ValueError("An expected prior 128K benchmark phase was incomplete")
        if not v["exact_actual_inputs_match_shared_dataset"]:
            raise ValueError("The source used different frozen load data")

    measured = run / "cache/triton"
    files = []
    for p in sorted(measured.glob("*/*")):
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink in compiler cache: {p.name}")
        if p.is_file() and p.suffix in SUFFIXES:
            files.append(safe_artifact(p.relative_to(run).as_posix()))
    if not any(p.suffix == ".npubin" for p in files):
        raise ValueError("The prior cache has no device binary")
    group_paths = {}
    target.mkdir()
    for rel in files:
        before = run / rel
        after = target / rel
        after.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(before, after)
        if rel.name.startswith("__grp__"):
            group = json.loads(before.read_bytes())["child_paths"]
            children = {}
            for name, value in group.items():
                path = Path(value)
                if not path.is_absolute() or path.resolve().parent != before.parent.resolve():
                    raise ValueError(f"Cached object escapes its group: {name}")
                if path.name != name or rel.parent / name not in files:
                    raise ValueError(f"Incomplete compiler cache group: {name}")
                children[name] = str(rel.parent / name)
            group_paths[str(rel)] = children
    receipt = {
        "identity": identity,
        "source_phase_sha256": {stage: sha(path) for stage, path in
                                (("warmup", warm), ("first_formal", first), ("second_formal", formal))},
        "files": {str(p): sha(target / p) for p in files},
        "group_member_paths": group_paths,
    }
    (target / "seed-manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"files": len(files), "groups": len(group_paths), "source_phase_sha256": receipt["source_phase_sha256"]}))


if __name__ == "__main__":
    seal(*(Path(p).resolve() for p in sys.argv[1:]))
