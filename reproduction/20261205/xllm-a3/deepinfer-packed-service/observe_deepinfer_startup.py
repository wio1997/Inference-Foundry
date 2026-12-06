"""Record host-visible 910C memory and process ownership during one startup."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time


def command(*args, timeout=8):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=True).stdout


def belongs_to(pid, container_id):
    try:
        membership = Path(f"/proc/{pid}/cgroup").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return "exited"
    except PermissionError:
        return "inaccessible"
    return "own" if container_id in membership else "external"


def summarize(raw, container_id):
    devices, processes = [], []
    for line in raw.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) < 5:
            continue
        address = re.fullmatch(r"(\d+)\s+(\d+)", fields[1])
        memory = re.search(r"(\d+)\s*/\s*65536$", fields[3])
        if address and memory and re.fullmatch(r"[0-9A-Fa-f:.]+", fields[2]):
            devices.append({
                "physical": int(address[1]), "chip": int(address[2]), "used_mib": int(memory[1])
            })
            continue
        if not address or len(fields) < 6 or not fields[2].isdigit():
            continue
        pid = int(fields[2])
        processes.append({
            "physical": int(address[1]), "chip": int(address[2]), "pid": pid, "name": fields[3],
            "reported_mib": int(fields[4]) if fields[4].isdigit() else None,
            "ownership": belongs_to(pid, container_id),
        })
    return {"devices": devices, "processes": processes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("quality_pointer", type=Path)
    parser.add_argument("previous_quality", type=Path)
    args = parser.parse_args()
    deadline = time.monotonic() + 11500
    with (args.stage / "startup-ownership.jsonl").open("w", buffering=1) as out:
        while time.monotonic() < deadline and not (args.stage / "run.exit").exists():
            quality = Path(args.quality_pointer.read_text().strip())
            if quality == args.previous_quality or not (quality/"container.id").is_file():
                time.sleep(4)
                continue
            if (quality/"models.json").is_file():
                break
            container_id = (quality/"container.id").read_text().strip()
            if not re.fullmatch(r"[a-f0-9]{64}", container_id):
                time.sleep(4)
                continue
            try:
                running, label = command("docker", "inspect", "--format",
                                         '{{.State.Running}} {{index .Config.Labels "task18.run"}}',
                                         container_id).strip().split()
                if running != "true" or label != f"task18-deepinfer285-{quality.suffix[1:]}":
                    break
                try:
                    row = summarize(command("npu-smi", "info", timeout=22), container_id)
                except subprocess.TimeoutExpired as exc:
                    partial = (exc.stdout or b"").decode(errors="replace")
                    row = summarize(partial, container_id)
                    row["observation_failure"] = "TimeoutExpired"
            except (subprocess.SubprocessError, ValueError) as exc:
                row = {"observation_failure": type(exc).__name__}
            row["observed_at"] = datetime.now(timezone.utc).isoformat()
            out.write(json.dumps(row) + "\n")
            time.sleep(8)


if __name__ == "__main__":
    main()
