"""Reorder waiting probes after the spare-node following-batch evidence closes."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
from time import monotonic, sleep


def evidence(path):
    report = json.loads(path.read_bytes())
    ranks = report["rank_details"]
    if sorted(row["ranks"]["rank"] for row in ranks) != [4, 5, 6, 7]:
        raise ValueError("The spare evidence lacks the four expected target ranks")
    for row in ranks:
        if not (row["full_host_capture"] and row["clock_and_http_boundary_passed"] and
                any(x.get("global_extend") and x.get("following_mode") == "prefill"
                    and x.get("copy_before") == "pending" and x.get("copy_after") == "ready"
                    and x.get("following_worker_overlap_ms", 0) > 0 for x in row["observations"])):
            raise ValueError("The evidence does not answer the queued following-batch question")


def snapshot(stage, prefix, phase, entry):
    if (stage / f"{prefix}.phase").read_text().strip() != phase or (stage / f"{prefix}.exit").exists():
        raise ValueError(f"The {prefix} controller is no longer waiting in the expected state")
    pid = int((stage / f"{prefix}.pid").read_text())
    argv = (Path("/proc") / str(pid) / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    if Path(argv[1]).name != entry or Path(argv[2]).resolve() != stage.resolve():
        raise ValueError("The wait PID does not belong to the expected task command")
    return pid, argv


def stop_waiter(stage, label, expected_phase, entry):
    pid, argv = snapshot(stage, label, expected_phase, entry)
    os.kill(pid, signal.SIGTERM)
    deadline = monotonic() + 60
    terminal = stage / f"{label}.exit"
    while monotonic() < deadline:
        if terminal.is_file() and terminal.read_text().strip() == "143":
            return pid, argv
        sleep(1)
    raise TimeoutError(f"The waiting {label} process did not record its own termination")


def archive_waiter(stage, label, history, log=None):
    history.mkdir()
    with (stage / f"{label}.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = [f"{label}.exit", f"{label}.phase", f"{label}.pid"]
        if log:
            names.append(log)
        for filename in names:
            source = stage / filename
            if source.is_file():
                source.rename(history / filename)


def launch(argv, directory, path, pid_file):
    with path.open("xb") as log:
        child = subprocess.Popen(argv, cwd=directory, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    target = pid_file.with_suffix(".next")
    target.write_text(f"{child.pid}\n")
    target.replace(pid_file)
    return child.pid


def reorder(work, spare_report, primary, prefix, adapter, trial):
    evidence(spare_report)
    candidate = Path((primary / "candidate.path").read_text().strip())
    if (candidate / "formal.phase").exists() or (trial / "active-run.path").exists():
        raise ValueError("A queued workload has already entered its model launch")
    stages = {"trial": (trial, "waiting-for-native-adapter-device-validation", "run_native_w8_prefill_formal_trial.sh"),
              "probe": (adapter, "waiting-for-preceding-diagnostic", "run_deepinfer_native_w8_prefill_adapter_probe.sh"),
              "run": (primary, "waiting-for-deepinfer-diagnostic-release", "run_cold32_following_target_trace.sh")}
    for name, (stage, phase, entry) in stages.items():
        snapshot(stage, name, phase, entry)
    if not (prefix / "pair.pid").is_file():
        raise ValueError("The ordered DeepInfer prefix diagnostic is missing")
    gate = work / "prefix-release"
    gate.mkdir()
    (gate / "run.pid").symlink_to(prefix / "pair.pid")
    (gate / "run.exit").symlink_to(prefix / "pair.exit")

    stopped = {}
    for name, (stage, phase, entry) in stages.items():
        stopped[name] = stop_waiter(stage, name, phase, entry)
    archive_waiter(adapter, "probe", work / "old-adapter-wait", "controller.log")
    archive_waiter(trial, "trial", work / "old-trial-wait")
    probe_command = stopped["probe"][1]
    probe_command[6] = str(gate)
    root = primary.parent
    restarted = {
        "adapter_probe_pid": launch(probe_command, root, adapter / "rerouted-controller.log", adapter / "probe.pid"),
        "cold256_trial_pid": launch(stopped["trial"][1], root, work / "trial-controller.log", trial / "trial.pid"),
    }
    report = {"spare_evidence_substituted": True,
              "stopped_waiting_pids": {key: value[0] for key, value in stopped.items()},
              "restarted": restarted, "predecessor": "DeepInfer 冷 32K 原生前缀诊断结束"}
    (work / "reorder.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "spare_report", "primary", "prefix", "adapter", "trial"):
        parser.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    args = {key: value.resolve(strict=True) for key, value in args.items()}
    with (args["work"] / "reorder.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(reorder(**args), ensure_ascii=False, indent=2), flush=True)
