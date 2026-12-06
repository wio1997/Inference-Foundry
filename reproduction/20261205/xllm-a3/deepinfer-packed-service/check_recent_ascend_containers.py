"""Reject an apparently idle lease while a recent Ascend container may still initialize."""
from datetime import datetime, timedelta, timezone
import json
import subprocess
import sys


def output(*args):
    return subprocess.run(args, text=True, capture_output=True, check=True, timeout=7).stdout


def pending(rows, cutoff):
    for row in rows:
        if not row["State"]["Running"] or row["HostConfig"]["Runtime"] != "ascend":
            continue
        started = datetime.fromisoformat(row["State"]["StartedAt"].replace("Z", "+00:00"))
        if started > cutoff:
            return True
    return False


def main():
    try:
        ids = output("docker", "ps", "--quiet").split()
        if ids:
            fields = '{{json .State}} {{json .HostConfig.Runtime}}'
            rows = []
            for line in output("docker", "inspect", "--format", fields, *ids).splitlines():
                state, runtime = line.rsplit(" ", 1)
                rows.append({"State": json.loads(state), "HostConfig": {"Runtime": json.loads(runtime)}})
            cutoff = datetime.now(timezone.utc) - timedelta(seconds=90)
            if pending(rows, cutoff):
                print("A recently started Ascend container may still be initializing")
                return 1
    except (subprocess.SubprocessError, ValueError, KeyError) as error:
        print(f"Unable to verify recent Ascend container starts: {type(error).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
