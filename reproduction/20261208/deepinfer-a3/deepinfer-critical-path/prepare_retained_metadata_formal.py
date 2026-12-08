"""Prepare the relocated DeepInfer candidate's same-node frozen workload."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path


MANIFEST_SHA256 = "7d547e74fff8f671ed66989c04ce7c4eb151a045cc87b4d735c7c8e881a654c7"
QUALITY_LAUNCH_SHA256 = "b80b163e77d5025b71fa4ea94ced5b43ca0bd0a47ae343d107e38bc4fe198c2a"


def digest(path):
    value = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def prepare(root, reference, quality_run):
    manifest = reference / "datasets/manifest.json"
    if digest(manifest) != MANIFEST_SHA256:
        raise ValueError("The reference uses a different frozen dataset manifest")
    destination = root / "datasets-verified"
    destination.mkdir(exist_ok=True)
    records = []
    for profile in json.loads(manifest.read_text())["profiles"]:
        relative = Path(profile["path"]).relative_to("/task")
        source = reference / relative
        name = f"{profile['phase']}_input_{profile['input_tokens']}.jsonl"
        if relative != Path("datasets") / name or digest(source) != profile["sha256"]:
            raise ValueError(f"Unexpected reference dataset: {relative}")
        target = destination / name
        if not target.exists():
            os.link(source, target)
        if not target.samefile(source) and digest(target) != profile["sha256"]:
            raise ValueError(f"A different dataset is already staged: {name}")
        records.append({"name": name, "sha256": profile["sha256"]})
    if len(records) != 8:
        raise ValueError("Expected eight frozen warmup/formal inputs")

    quality = quality_run / "quality.json"
    result = json.loads(quality.read_text())
    if (result['input_tokens'], len(result['cases']), len(result['short_controls'])) != (131072, 16, 2):
        raise ValueError("The same-node source did not complete the required 128K fixed answers")
    if not all(row['exact_rendered_answer'] for rows in (result['cases'], result['short_controls']) for row in rows):
        raise ValueError("The quality seed source did not pass all fixed answers")
    candidate = root / "candidate"
    launcher = candidate / "run_relocated_quality.sh"
    if digest(launcher) != QUALITY_LAUNCH_SHA256:
        raise ValueError("The same-node serving launcher differs from the validated quality service")
    expected_overlay = candidate / "packed-overlay.sha256"
    if expected_overlay.read_bytes() != (quality_run / expected_overlay.name).read_bytes():
        raise ValueError("The same-node source uses a different packed attention overlay")
    code = launcher.read_text()
    anchor = 'printf \'%s\\n\' "$out" >"$run_pointer"\n'
    if code.count(anchor) != 1:
        raise ValueError("Could not identify the output creation boundary")
    command = ('ionice -c 3 nice -n 15 python3 -B "$root/seed_retained_metadata_quality.py"'
               ' "$TASK18_DEEPINFER_QUALITY_SOURCE" "$packed_overlay" "$out"\n')
    with (candidate / "run_retained_formal.sh").open("x") as stream:
        stream.write(code.replace(anchor, command + anchor, 1))
    return {"frozen_inputs": records, "manifest_sha256": MANIFEST_SHA256,
            "same_node_quality_sha256": digest(quality), "overlay_manifest_sha256": digest(expected_overlay)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference_runtime", type=Path)
    parser.add_argument("quality_run", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(*(p.resolve(strict=True) for p in vars(args).values())), indent=2))
