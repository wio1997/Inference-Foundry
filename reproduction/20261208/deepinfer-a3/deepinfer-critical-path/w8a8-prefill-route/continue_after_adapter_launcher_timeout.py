"""Continue the existing model trial when only an already-drained probe launcher times out."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep

OLD = '[[ $(cat "$adapter/probe.exit") == 0 ]] || exit 77'
NEW = '''status=$(cat "$adapter/probe.exit")
[[ "$status" == 0 || "$status" == 124 ]] || exit 77
if [[ "$status" == 124 ]]; then
    python3 -B "$adapter/continue_after_adapter_launcher_timeout.py" "$adapter" "$stage" --verify
fi'''


def wait_exit(path, seconds):
    end = monotonic() + seconds
    while monotonic() < end:
        if path.is_file() and path.stat().st_size:
            return int(path.read_text())
        sleep(3)
    raise TimeoutError(f"Timed out waiting for {path.name}")


def verify(adapter):
    q = json.loads((adapter / "adapter-postworkers-proof.json").read_bytes())
    if (q["native_context_closed_ranks"] != list(range(16))
            or q["remaining_container_processes"] != {"pt_elastic": 1}
            or q["physical_npus_without_processes"] != 8
            or [(s["nominal_rows"], s["ranks"]) for s in q["shapes"]] != [(512, 16), (2048, 16), (2054, 16)]
            or q["probe_stdout_sha256"] != sha256((adapter / "probe.jsonl").read_bytes()).hexdigest()):
        raise ValueError("The completed rank data or launcher-only timeout evidence did not match")
    label = f"label=task18.run=task18-deepinfer-w8-adapter-{adapter.name.rsplit('.', 1)[-1]}"
    active = subprocess.check_output(["docker", "ps", "--filter", label, "--format", "{{.Names}}"],
                                     text=True, timeout=15)
    if active.strip():
        raise ValueError("The probe still owns a running container")


def resume(adapter, stage):
    status = wait_exit(adapter / "probe.exit", 600)
    if status == 0:
        return {"original_trial_still_eligible": True}
    if status != 124:
        raise ValueError(f"The probe exit {status} does not match the launcher-only timeout")
    verify(adapter)
    previous = json.loads((adapter / "prior-formal-controller-args.json").read_bytes())
    if wait_exit(stage / "trial.exit", 90) != 77 or (stage / "active-run.path").exists():
        raise ValueError("The previous trial did not stop while waiting at the original gate")
    if int((stage / "trial.pid").read_text()) != previous["pid"]:
        raise ValueError("A different trial controller has already taken over")
    argv = previous["argv"]
    launcher = Path(argv[1]).resolve(strict=True)
    contents = launcher.read_text()
    if contents.count(OLD) != 1:
        raise ValueError("The reviewable trial launcher changed")
    new = stage / "run-trial-after-drained-launcher.sh"
    with new.open("x") as output:
        output.write(contents.replace(OLD, NEW, 1))
    subprocess.run(["bash", "-n", str(new)], check=True)
    with (stage / "trial.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = stage / "original-predecessor-check"
        old.mkdir()
        for name in ("trial.exit", "trial.phase", "trial.pid"):
            (stage / name).rename(old / name)
    argv[1] = str(new)
    with (stage / "drained-predecessor-controller.log").open("xb") as log:
        process = subprocess.Popen(argv, cwd=adapter.parent, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    pid_file = stage / "trial.pid.next"
    pid_file.write_text(f"{process.pid}\n")
    pid_file.replace(stage / "trial.pid")
    return {"formal_trial_pid": process.pid, "probe_exit": 124, "native_context_released": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    adapter = args.adapter.resolve(strict=True)
    stage = args.stage.resolve(strict=True)
    if args.verify:
        verify(adapter)
    else:
        with (adapter / "resume-formal.lock").open("ab") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(json.dumps(resume(adapter, stage), indent=2), flush=True)
