"""Prepare private quality launches and verify the paired fixed-answer scores."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys


SPLITS = (22, 5)
LENGTHS = (32768, 65536, 131072, 262144)
MODEL = "Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8"
IMAGE = "sha256:08367522c4f9803fb876808c2cd4afe459e7e2b0adaab5a0daf36061edf8e517"


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(stage, measured):
    sys.path.insert(0, str(measured))
    from collect_sglang_standby_assets import files_for
    from stage_sglang_two_donor_runtime import copy_verified, prepare_runtime_dirs

    original = read(measured / "launch-preflight.json")
    if not original["matched_launch_except_provider"]:
        raise ValueError("Reference launches were prepared with different settings")
    variants = {}
    for split in SPLITS:
        old = measured / f"split-{split}"
        new = stage / f"split-{split}"
        old_launch = old / "launch.sh"
        plan = original["variants"][str(split)]
        if file_hash(old_launch) != plan["launch_sha256"]:
            raise ValueError("The measured launcher changed")
        old_runtime = Path((old / "runtime.path").read_text().strip()).resolve(strict=True)
        new_runtime = new / "runtime"
        if not old_runtime.is_relative_to(old) or not new_runtime.is_relative_to(new):
            raise ValueError("Runtime lies outside its private experiment directory")
        old_name = (old / "name").read_text().strip()
        new_name = f"task18-retrieval-{stage.name.rsplit('.', 1)[-1]}-{split}"
        source = shlex.split(old_launch.read_text())
        new_runtime.mkdir(parents=True)
        definition = read(old_runtime / "asset-plan.json")["files"]
        for relative in files_for(old_runtime, old_launch):
            original_file, staged_file = old_runtime / relative, new_runtime / relative
            if original_file.is_dir():
                staged_file.mkdir(parents=True, exist_ok=True)
            else:
                digest = definition.get(str(relative)) or file_hash(original_file)
                copy_verified(original_file, staged_file, digest)
        prepare_runtime_dirs(source, new_runtime)
        args = [arg.replace(str(old_runtime), str(new_runtime)).replace(old_name, new_name) for arg in source]
        if [arg.replace(str(new_runtime), str(old_runtime)).replace(new_name, old_name) for arg in args] != source:
            raise ValueError("Quality launch changed serving options")
        launch = new / "launch.sh"
        launch.write_text(shlex.join(args) + "\n")
        (new / "name").write_text(new_name + "\n")
        variants[str(split)] = {
            "measured_launch_sha256": plan["launch_sha256"],
            "quality_launch_sha256": file_hash(launch),
            "provider_library_sha256": plan["provider_library_sha256"],
        }
    return {"same_measured_argv_except_private_path_and_container_name": True, "variants": variants}


def checked_cells(path, split, length):
    data = read(path)
    if (data["variant"], data["input_tokens"], data["concurrency"], data["prompt_encoding"]) != (
        str(split), length, 16, "deepseek-v4.1-chat",
    ):
        raise ValueError(f"Unexpected retrieval condition in {path.name}")
    cases, controls = data["cases"], data["short_controls"]
    if (sorted(row["slot"] for row in cases) != list(range(16))
            or len({row["input_fingerprint"] for row in cases}) != 16
            or any(row["prompt_tokens"] != length or not 0 < row["generated_tokens"] <= 64 for row in cases)):
        raise ValueError("Wrong request coverage or token lengths")
    if sorted(row["slot"] for row in controls) != [0, 1]:
        raise ValueError("Both positive controls are required")
    return sorted(cases, key=lambda row: row["slot"]), sorted(controls, key=lambda row: row["slot"])


def audit(stage, measured):
    witness = read(stage / "launch-witness.json")
    reference = read(measured / "launch-preflight.json")
    for split in SPLITS:
        arm = stage / f"split-{split}"
        plan = reference["variants"][str(split)]
        actual = read(arm / "provider-mapped.json")
        if (file_hash(arm / "launch.sh") != witness["variants"][str(split)]["quality_launch_sha256"]
                or actual["mapped_processes"] != 16 or actual["provider_sha256"] != plan["provider_library_sha256"]
                or actual["device_objects"] != plan["provider_device_objects"]
                or (arm / "image.txt").read_text().strip() != IMAGE
                or [row["id"] for row in read(arm / "models.json")["data"]] != [MODEL]):
            raise ValueError("Model, provider or launcher differs from the measured arm")
    profiles = {}
    metric = "retrieved_only_expected_code"
    for length in LENGTHS:
        paths = [stage / f"split-{split}" / f"retrieval-{length}.json" for split in SPLITS]
        (left, old_controls), (right, new_controls) = (
            checked_cells(path, split, length) for path, split in zip(paths, SPLITS)
        )
        for before, after in ((left, right), (old_controls, new_controls)):
            if any(a["input_fingerprint"] != b["input_fingerprint"] for a, b in zip(before, after)):
                raise ValueError("The two providers received different token IDs")
        profiles[str(length)] = {
            "fixed_cases": len(left),
            "positive_controls_correct": {str(split): sum(r[metric] for r in rows) for split, rows in
                                          zip(SPLITS, (old_controls, new_controls))},
            "retrieved_only_expected_code": {str(split): sum(r[metric] for r in rows) for split, rows in
                                             zip(SPLITS, (left, right))},
            "baseline_only_correct": sum(a[metric] and not b[metric] for a, b in zip(left, right)),
            "candidate_only_correct": sum(b[metric] and not a[metric] for a, b in zip(left, right)),
            "response_digests_equal": sum(a["rendered_fingerprint"] == b["rendered_fingerprint"]
                                          for a, b in zip(left, right)),
            "receipts_sha256": {str(split): file_hash(path) for split, path in zip(SPLITS, paths)},
        }
    return {"scope": "Paired fixed-answer catalogue retrieval, C16, generated tokens capped at 64.",
            "model": MODEL, "image": IMAGE, "verified_launch": witness, "profiles": profiles}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "audit"))
    parser.add_argument("stage", type=Path)
    parser.add_argument("measured", type=Path)
    args = parser.parse_args()
    action = prepare if args.action == "prepare" else audit
    print(json.dumps(action(args.stage.resolve(strict=True), args.measured.resolve(strict=True)), indent=2))
