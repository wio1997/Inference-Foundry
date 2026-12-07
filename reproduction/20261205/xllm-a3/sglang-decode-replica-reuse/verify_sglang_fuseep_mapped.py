"""Verify the selected provider is present in the running SGLang worker maps."""

import argparse
import json
from pathlib import Path
import subprocess


DEVICE_CHECK = """
from hashlib import sha256
from pathlib import Path
import json, os, sys
library = Path(sys.argv[1])
expected = sys.argv[2]
objects = json.loads(sys.argv[3])
actual = sha256(library.read_bytes()).hexdigest()
if actual != expected:
    raise SystemExit("Provider library hash differs inside the serving container")
stat = library.stat()
expected_dev = (os.major(stat.st_dev), os.minor(stat.st_dev))
pids = []
for entry in Path("/proc").iterdir():
    if not entry.name.isdecimal():
        continue
    try:
        maps = (entry / "maps").read_text(errors="replace")
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) >= 5 and int(fields[4]) == stat.st_ino:
            if tuple(int(part, 16) for part in fields[3].split(":")) == expected_dev:
                pids.append(int(entry.name))
                break
if len(pids) < 16:
    raise SystemExit(f"Expected the selected provider on all 16 workers, found {len(pids)}")
for name, digest in objects.items():
    if sha256(Path(name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Provider device object differs inside the serving container: {name}")
print(json.dumps({"provider_sha256": actual, "mapped_processes": len(pids), "device_objects": objects}))
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("container")
    parser.add_argument("preflight", type=Path)
    parser.add_argument("split", choices=("22", "5"))
    args = parser.parse_args()
    entry = json.loads(args.preflight.read_bytes())["variants"][args.split]
    subprocess.run(["docker", "exec", args.container, "python3", "-B", "-c", DEVICE_CHECK,
                    entry["provider_container_library"], entry["provider_library_sha256"],
                    json.dumps(entry["provider_device_objects"])], check=True, timeout=25)
