"""Capture a role's NPU ownership and compile evidence around a benchmark window."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess


COMPILE_MARKER = re.compile(
    r"Starting torch\.compile|torch\.compile took|Graph capturing finished|Capture .*graph (start|end)|"
    r"Recompiling|compilation cache miss|Triton compilation|(?:opc|ccec).*(?:start|compile)|"
    r"building (?:torch|extension|kernel)",
    re.I,
)


def snapshot(args):
    raw = subprocess.check_output(["docker", "inspect", args.container], text=True, timeout=15)
    container = json.loads(raw)[0]
    assert container["Config"]["Labels"]["repro.scope"] == "foundry-1p1d"
    assert container["State"]["Running"], args.container
    npu = subprocess.check_output(["npu-smi", "info"], text=True, timeout=20)
    args.output.with_suffix(".npu.txt").write_text(npu)
    rows = []
    for line in npu.splitlines():
        fields = [col.strip() for col in line.split("|")[1:-1]]
        if len(fields) < 4 or not re.fullmatch(r"\d+\s+\d+", fields[0]) or not fields[1].isdigit():
            continue
        card, chip = map(int, fields[0].split())
        pid = int(fields[1])
        own = container["Id"] in (Path("/proc") / str(pid) / "cgroup").read_text()
        rows.append({"device": 2 * card + chip, "pid": pid, "owned": own})
    assert all(row["owned"] for row in rows), rows
    assert {row["device"] for row in rows} == set(range(16)), rows

    caches = {}
    for folder in args.cache:
        for item in folder.rglob("*"):
            if item.is_file() and not item.is_symlink() and item.suffix != ".lock":
                info = item.stat()
                caches[str(item)] = [info.st_size, info.st_mtime_ns]
    return {
        "utc": datetime.now(timezone.utc).isoformat(), "name": args.container,
        "container_id": container["Id"], "image_id": container["Image"],
        "devices": rows, "cache": caches,
        "rank_log_bytes": {str(path): path.stat().st_size for path in args.log},
    }


def changes(before, current):
    assert before["container_id"] == current["container_id"], "service generation changed"
    assert before["rank_log_bytes"].keys() == current["rank_log_bytes"].keys()
    markers = {}
    for name, offset in before["rank_log_bytes"].items():
        assert current["rank_log_bytes"][name] >= offset, name
        with Path(name).open("rb") as f:
            f.seek(offset)
            text = f.read(current["rank_log_bytes"][name] - offset).decode(errors="replace")
        matches = [line for line in text.splitlines() if COMPILE_MARKER.search(line)]
        if matches:
            markers[name] = matches
    keys = before["cache"].keys() | current["cache"].keys()
    cache_changes = sorted(key for key in keys if before["cache"].get(key) != current["cache"].get(key))
    return {"compile_markers": markers, "cache_changes": cache_changes, "observed_activity": bool(markers or cache_changes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--cache", type=Path, action="append", required=True)
    parser.add_argument("--log", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    result = snapshot(args)
    if args.compare:
        result["compile_activity"] = changes(json.loads(args.compare.read_text()), result)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"path": str(args.output), "occupied_devices": 16, "observed_activity": result.get("compile_activity", {}).get("observed_activity")}))


if __name__ == "__main__":
    main()
