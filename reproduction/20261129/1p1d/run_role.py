"""Hold the existing device locks while running an owned PD role container."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time


IMAGE = "sha256:a2693e133114a44d6483513004b8e6edc4a54ae3e53a56783111ce2a310e034c"


def write_status(state_dir, phase, **fields):
    tmp = state_dir / ".state.tmp"
    tmp.write_text(json.dumps({"phase": phase, "pid": os.getpid(), "time": time.time(), **fields}) + "\n")
    tmp.replace(state_dir / "state.json")


def verify_idle(state_dir):
    snapshot = subprocess.check_output(["npu-smi", "info"], text=True, timeout=25)
    (state_dir / "npu-preflight.txt").write_text(snapshot)
    if not all(f"No running processes found in NPU {i}" in snapshot for i in range(8)):
        raise RuntimeError("another process is using an NPU")
    if snapshot.count("65536") != 16:
        raise RuntimeError("unexpected NPU inventory")


def terminate(_signal, _frame):
    raise InterruptedError("role stopped")


def docker_command(args, root, state_dir, name):
    devs = [f"/dev/davinci{i}" for i in range(16)] + ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"]
    readonly = ["/usr/local/Ascend/driver", "/usr/local/Ascend/firmware", "/usr/local/dcmi", "/etc/ascend_install.info", "/etc/hccn.conf"]
    command = [
        "docker", "run", "--name", name, "--label", f"repro.scope=foundry-1p1d",
        "--label", f"repro.attempt={args.attempt}", "--network", "host", "--ipc", "private",
        "--shm-size", "512g", "--ulimit", "memlock=-1", "--cap-add", "IPC_LOCK", "--pids-limit", "32768",
        "--memory", "1500g", "--security-opt", "seccomp=unconfined",
        "-v", f"{Path(__file__).with_name('native_pd.py')}:/entry.py:ro", "-v", f"{state_dir}:/task", "-v", f"{args.model}:/model:ro",
        "-e", "HF_HUB_OFFLINE=1", "-e", "TMPDIR=/task/tmp", "-e", "XDG_CACHE_HOME=/task/cache",
        "-e", "TRITON_CACHE_DIR=/task/cache/triton", "-e", "ASCEND_PROCESS_LOG_PATH=/task/ascend-logs",
        "-e", "ASCEND_WORK_PATH=/task/ascend-work", "-e", "PYTHONPYCACHEPREFIX=/task/cache/pycache",
    ]
    for path in devs:
        command += ["--device", path]
    for path in readonly:
        if Path(path).exists():
            command += ["-v", f"{path}:{path}:ro"]

    shell = (
        'set -e; source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || '
        'source /usr/local/Ascend/cann-9.2.1/set_env.sh; '
        'export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}; '
        'exec python3 /entry.py "$@"'
    )
    command += ["--entrypoint", "bash", IMAGE, "-lc", shell, "native-role", "--role", args.role, "--ip", args.ip]
    return command + ["--nic", args.nic, "--profile", args.profile, "--decode-dp-size", str(args.decode_dp_size), "--prefill-hccl-buffsize", str(args.prefill_hccl_buffsize), "--out", "/task/ranks"]


def owned(name, attempt):
    result = subprocess.run(
        ["docker", "inspect", "--format", '{{index .Config.Labels "repro.attempt"}}', name],
        text=True, capture_output=True, timeout=20,
    )
    return result.returncode == 0 and result.stdout.strip() == attempt


def stop_owned(name, attempt, state_dir):
    while owned(name, attempt):
        status = subprocess.check_output(["docker", "inspect", "--format", "{{.State.Status}}", name],
                                         text=True, timeout=20).strip()
        if status in {"exited", "dead", "created"}:
            return
        write_status(state_dir, "stopping-owned-container", container=name)
        try:
            subprocess.run(["docker", "stop", "--time", "35", name], check=True, timeout=55)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            time.sleep(3)


def run(args, root):
    name = f"foundry-pd-{args.attempt}-{args.role}"
    state_dir = root / "runs" / name
    state_dir.mkdir(parents=True, exist_ok=False)
    for child in ("tmp", "cache", "ascend-logs", "ascend-work"):
        (state_dir / child).mkdir()
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)

    with ExitStack() as locks:
        try:
            if not (args.pool_lock_dir.is_dir() and args.legacy_lock_dir.is_dir()):
                raise RuntimeError("shared device lock directory missing")
            for i in range(16):
                for path in (args.pool_lock_dir / str(i), args.legacy_lock_dir / f"device-{i}.lock"):
                    handle = locks.enter_context(path.open("a"))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verify_idle(state_dir)
            write_status(state_dir, "locks-held")
            deadline = time.monotonic() + 90
            while not (state_dir / "start").exists():
                if (state_dir / "cancel").exists() or time.monotonic() >= deadline:
                    raise InterruptedError("pair did not commit")
                time.sleep(1)

            verify_idle(state_dir)
            if args.argv:
                command = json.loads(args.argv.read_text())
                assert command[:2] == ["docker", "run"]
                assert command[command.index("--name") + 1] == name
                assert f"repro.attempt={args.attempt}" in command
            else:
                command = docker_command(args, root, state_dir, name)
            (state_dir / "docker-argv.json").write_text(json.dumps(command, indent=2) + "\n")
            with (state_dir / "docker.log").open("x") as log:
                proc = subprocess.Popen(command, cwd=state_dir, stdout=log, stderr=log)
            write_status(state_dir, "launched", container=name, docker_pid=proc.pid)
            deadline = time.monotonic() + args.duration
            while proc.poll() is None:
                if (state_dir / "cancel").exists() or time.monotonic() >= deadline:
                    raise InterruptedError("role window ended")
                time.sleep(2)
            raise RuntimeError(f"docker exited with status {proc.returncode}")
        except Exception as exc:
            write_status(state_dir, "closing", reason=str(exc))
            raise
        finally:
            if (state_dir / "state.json").exists():
                previous = json.loads((state_dir / "state.json").read_text())
                stop_owned(name, args.attempt, state_dir)
                write_status(state_dir, "closed", reason=previous.get("reason"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--role", choices=("prefill", "decode"), required=True)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--nic", required=True)
    parser.add_argument("--pool-lock-dir", type=Path, required=True)
    parser.add_argument("--legacy-lock-dir", type=Path, required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--argv", type=Path, help="Use the rendered role command instead of a native launch")
    parser.add_argument("--profile", choices=("flashcomm1", "swa"), default="flashcomm1")
    parser.add_argument("--decode-dp-size", type=int, choices=(4, 8), default=8)
    parser.add_argument("--prefill-hccl-buffsize", type=int, default=1024)
    parser.add_argument("--duration", type=int, default=5400)
    args = parser.parse_args()
    if not re.fullmatch(r"(?:native|sglang)[1-9][0-9]*", args.attempt):
        parser.error("attempt must be nativeN or sglangN with a positive integer N")
    assert (args.model / "quant_model_weights.safetensors.index.json").is_file(), args.model
    run(args, args.root.resolve())


if __name__ == "__main__":
    main()
