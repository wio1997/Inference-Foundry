"""Compare retained cold-64K deployment, ownership and prelaunch receipts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex


VOLATILE_INFO = {"startup_time", "scheduler_pids", "internal_states"}
RELOCATED_FILES = {"launch.sh", "launch-review.json", "name"}
DEVICE = re.compile(r"^\|\s*\d+\s+Ascend\S*\s*\|\s*(\w+)\s*\|\s*[-.\d]+\s+(\d+)\s+")
CHIP = re.compile(r"^\|\s*\d+\s+(\d+)\s*\|\s*[0-9A-Fa-f:.]+\s*\|\s*(\d+)\s+"
                  r"[-\d]+\s*/\s*[-\d]+\s+(\d+)\s*/\s*(\d+)")


def receipt(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def normalize_launch(stage):
    args = shlex.split((stage / "launch.sh").read_text())
    name = (stage / "name").read_text().strip()
    name_index = args.index("--name") + 1
    assert args[name_index] == name and args.count(f"task18.run={name}") == 1
    args[name_index] = "<service-name>"
    args[args.index(f"task18.run={name}")] = "task18.run=<service-name>"
    for i, item in enumerate(args[1:], 1):
        if args[i - 1] == "-v" and item.startswith(f"{stage}/"):
            args[i] = item.replace(f"{stage}/", "<stage>/", 1)
    return args


def manifest(stage):
    return {path: digest for digest, path in
            (line.split(maxsplit=1) for line in (stage / "inputs.sha256").read_text().splitlines())
            if path not in RELOCATED_FILES}


def prelaunch_devices(path):
    raw = path.read_bytes()
    temperatures, chips, health = [], {}, []
    for line in raw.decode(errors="replace").splitlines():
        if match := DEVICE.match(line):
            health.append(match[1])
            temperatures.append(int(match[2]))
        if match := CHIP.match(line):
            chip, active, used, capacity = map(int, match.groups())
            assert chip not in chips
            chips[chip] = (active, used, capacity)
    assert len(temperatures) == len(chips) == len(health) == 16
    return {
        "source_sha256": sha256(raw).hexdigest(),
        "npu_smi_version": re.search(rb"npu-smi ([\d.]+)", raw)[1].decode(),
        "logical_devices": sorted(chips),
        "all_healthy": set(health) == {"OK"},
        "aicore_utilization_range_percent": [min(c[0] for c in chips.values()), max(c[0] for c in chips.values())],
        "temperature_range_c": [min(temperatures), max(temperatures)],
        "hbm_used_range_mib": [min(c[1] for c in chips.values()), max(c[1] for c in chips.values())],
    }


def collect(stage):
    accepted, = (stage / "runtime/results/sglang").glob("*/accepted_phases.json")
    data, accepted_sha = receipt(accepted)
    assert {(row["input_tokens"], row["phase"]) for row in data["phase_checks"]} == {
        (65536, "warmup"), (65536, "formal")
    }
    assert all(not row["steady_activity"]["observed_activity"] for row in data["phase_checks"])
    ownership = (accepted.parent / "ownership.jsonl").read_bytes()
    rows = [row for row in map(json.loads, ownership.splitlines()) if row["tag"].startswith("65536_formal_")]
    assert rows and all("own" in row and "foreign" in row for row in rows)
    info, info_sha = receipt(accepted.parent / "server_info_before.json")
    assert info["status"] == "ready" or info["status"] == "ok"
    cfg = stage / "runtime/configs/aisbench_sglang_formal_65536.py"
    env = {
        "accepted_phases_sha256": accepted_sha,
        "server_info_before_sha256": info_sha,
        "client_config_sha256": sha256(cfg.read_bytes()).hexdigest(),
        "prelaunch": prelaunch_devices(stage / "npu-before.txt"),
        "ownership": {
            "source_sha256": sha256(ownership).hexdigest(),
            "formal_samples": dict(sorted(Counter(row["tag"].rsplit("_", 1)[1] for row in rows).items())),
            "own_process_counts": sorted({row["own"] for row in rows}),
            "samples_with_foreign_process": sum(bool(row["foreign"]) for row in rows),
        },
    }
    return env, info, manifest(stage), normalize_launch(stage)


def compare(control, repeat):
    before, original_info, original_files, original_launch = collect(control)
    after, repeat_info, repeat_files, repeat_launch = collect(repeat)
    changed_fields = sorted(key for key in original_info.keys() | repeat_info.keys()
                            if original_info.get(key) != repeat_info.get(key))
    changed_files = sorted(key for key in original_files.keys() | repeat_files.keys()
                           if original_files.get(key) != repeat_files.get(key))
    return {
        "scope": "NPU temperature and HBM are prelaunch measurements only. Ownership reflects recorded formal samples. "
                 "The server and input digests identify the retained evidence at the checked boundaries.",
        "same_normalized_launch": original_launch == repeat_launch,
        "different_frozen_inputs": changed_files,
        "server_info_differing_fields": changed_fields,
        "server_info_differences_except_startup_and_runtime_state": [
            field for field in changed_fields if field not in VOLATILE_INFO
        ],
        "deterministic_inference": [original_info.get("enable_deterministic_inference"),
                                    repeat_info.get("enable_deterministic_inference")],
        "control": before,
        "repeat": after,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("repeat", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.control.resolve(strict=True), args.repeat.resolve(strict=True)), indent=2))
