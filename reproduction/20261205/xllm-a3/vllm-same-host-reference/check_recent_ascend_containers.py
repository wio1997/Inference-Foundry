"""Reject an apparently idle lease while a recent Ascend container may still initialize."""
from datetime import datetime, timedelta, timezone
import subprocess
import sys


def output(*args):
    return subprocess.run(args, text=True, capture_output=True, check=True, timeout=7).stdout


def docker_time(stamp):
    """Normalize Docker's RFC3339Nano UTC timestamps for Python 3.9."""
    if not stamp.endswith("Z"):
        return datetime.fromisoformat(stamp)
    seconds, sep, fraction = stamp[:-1].partition(".")
    micros = "." + fraction.ljust(6, "0")[:6] if sep else ""
    return datetime.fromisoformat(seconds + micros + "+00:00")


def pending(rows, cutoff):
    return any(
        runtime == "ascend" and running == "true" and docker_time(stamp) > cutoff
        for runtime, running, stamp in rows
    )


def main():
    try:
        ids = output("docker", "ps", "--quiet").split()
        if ids:
            fields = "{{.HostConfig.Runtime}} {{.State.Running}} {{.State.StartedAt}}"
            rows = [line.split() for line in output("docker", "inspect", "--format", fields, *ids).splitlines()]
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
