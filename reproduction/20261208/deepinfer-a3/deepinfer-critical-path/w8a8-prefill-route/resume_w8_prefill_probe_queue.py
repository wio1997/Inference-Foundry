"""Recover the existing probe queue after the recorded missing-module failure."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep

MISSING = "No module named 'xllm_fused_ep_layout'"


def live(pid):
    try:
        state = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


def await_terminal(stage, leaf, pid):
    deadline = monotonic() + 480
    while monotonic() < deadline:
        terminal = stage / leaf
        if terminal.is_file() and not live(pid):
            return int(terminal.read_text())
        sleep(5)
    raise TimeoutError(f"Original controller {pid} did not reach a verified terminal state")


def move_failed(stage, group, files, retry):
    destination = retry / "prior-queue" / group
    destination.mkdir(parents=True)
    for leaf in files:
        path = stage / leaf
        if path.is_file():
            path.rename(destination / leaf)


def atomic_text(path, value):
    draft = path.with_suffix(path.suffix + ".next")
    draft.write_text(value)
    draft.replace(path)


def launch(argv, root, log, pid_file):
    with log.open("xb") as target:
        process = subprocess.Popen(argv, cwd=root, stdin=subprocess.DEVNULL,
                                   stdout=target, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_text(pid_file, f"{process.pid}\n")
    return process.pid


def recover(retry):
    root = retry.parent
    specs = json.loads((retry / "original-queue.json").read_bytes())
    cpu_pid = int((retry / "cpu-import.pid").read_text())
    if await_terminal(retry, "cpu-import.exit", cpu_pid) != 0:
        raise RuntimeError("The replacement module did not pass CPU import")
    if "verified import chain and exact CPU scale slots" not in (retry / "cpu-import.log").read_text():
        raise RuntimeError("The replacement module did not reach the exact CPU scale check")

    probe = specs["device_probe"]
    original = Path(probe["stage"])
    if await_terminal(original, "probe.exit", probe["pid"]) == 0:
        raise RuntimeError("The original device probe did not fail")
    if MISSING not in (original / "probe.log").read_text():
        raise RuntimeError("This recovery only addresses the recorded missing module")

    burst, prefix, review = (specs[k] for k in ("burst_pair", "prefix_pair", "burst_audit"))
    for spec in (burst, prefix):
        stage = Path(spec["stage"])
        if await_terminal(stage, "pair.exit", spec["pid"]) != 77:
            raise RuntimeError("The dependent pair stopped for a reason other than the failed precursor")
        if any(stage.glob("*/active-run.path")):
            raise RuntimeError("A dependent arm has already submitted NPU work")
    review_stage = Path(review["stage"])
    if await_terminal(review_stage, "accounting.exit", review["pid"]) == 0:
        raise RuntimeError("The existing CPU evaluator already completed successfully")
    if (review_stage / "cold256-burst-evaluation.json").exists():
        raise RuntimeError("The existing evaluator already left a result")

    route_args = probe["argv"].copy()
    route_args[1:3] = [str(retry / "run_deepinfer_w8_route_probe.sh"), str(retry)]
    route_pid = launch(route_args, root, retry / "controller.log", retry / "probe.pid")
    if not live(route_pid):
        raise RuntimeError("Corrected probe controller did not start")

    launched = {"device_probe": route_pid}
    for group, spec in (("burst_pair", burst), ("prefix_pair", prefix)):
        stage = Path(spec["stage"])
        args = spec["argv"].copy()
        if group == "burst_pair":
            args[5] = str(retry)
        with (stage / "pair.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            move_failed(stage, group, ("pair.exit", "pair.pid", "pair.phase", "pair.log",
                                      "controller.log", "run.log"), retry)
        launched[group] = launch(args, root, stage / "recovery-controller.log", stage / "pair.pid")

    move_failed(review_stage, "burst_audit", ("accounting.exit", "accounting.pid", "accounting.log",
                                            "cold256-burst-evaluation.json.tmp"), retry)
    args = review["argv"]
    log = review_stage / "accounting.log"
    result = review_stage / "cold256-burst-evaluation.json"
    shell = [
        "/bin/bash", "-c",
        '"$@" >"$0.next"; rc=$?; if [[ "$rc" == 0 ]]; then mv -f -- "$0.next" "$0"; fi; '
        'printf "%s\\n" "$rc" >"$(dirname -- "$0")/accounting.exit.next"; '
        'mv -f -- "$(dirname -- "$0")/accounting.exit.next" "$(dirname -- "$0")/accounting.exit"; exit "$rc"',
        str(result), "nice", "-n", "15", "ionice", "-c", "3", *args
    ]
    launched["burst_audit"] = launch(shell, root, log, review_stage / "accounting.pid")
    atomic_text(retry / "recovered-queue.json", json.dumps(launched, indent=2) + "\n")
    return launched


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retry", type=Path)
    retry = parser.parse_args().retry.resolve(strict=True)
    with (retry / "recovery.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (retry / "probe.pid").exists():
            raise SystemExit("The corrected probe has already been submitted")
        print(json.dumps(recover(retry), indent=2), flush=True)
